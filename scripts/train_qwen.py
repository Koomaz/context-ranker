import argparse
import json
import math
import os
import statistics
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from src.data import DATA, ROOT, load_chats, sha256, validate_submission, write_json
from src.metrics import evaluate
from src.sft import encode_prompt, encode_training, guarded_answer

PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors")


def select_cuda(torch, precision):
    count = torch.cuda.device_count()
    if count == 0:
        raise RuntimeError("CUDA is unavailable in this PyTorch environment or GPU selection")
    if count != 1:
        raise RuntimeError("Make one CUDA device visible with CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if precision == "bf16" and not native_bf16:
        raise RuntimeError("This GPU has no native BF16 support. Use --precision fp16.")
    dtype = torch.float16 if precision == "fp16" or not native_bf16 else torch.bfloat16
    available, total = torch.cuda.mem_get_info(device)
    return device, dtype, {
        "visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "name": torch.cuda.get_device_name(device),
        "compute_capability": torch.cuda.get_device_capability(device),
        "cuda": torch.version.cuda,
        "native_bf16": native_bf16,
        "precision": str(dtype).removeprefix("torch."),
        "free_before_load_mib": available / 2**20,
        "total_mib": total / 2**20,
    }


def probe_cuda(torch, device, dtype):
    import bitsandbytes as bnb
    from accelerate import Accelerator
    from peft import LoraConfig
    from transformers import Qwen3ForCausalLM, Trainer

    layer = bnb.nn.Linear4bit(256, 256, bias=False, quant_type="nf4", compute_dtype=dtype)
    layer.requires_grad_(False).to(device)
    adapter = torch.nn.Linear(256, 256, bias=False, device=device)
    optimizer = bnb.optim.AdamW8bit(adapter.parameters())
    values = torch.randn(4, 256, device=device, dtype=dtype, requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=dtype):
        prediction = layer(values) + adapter(values)
        loss = prediction.float().square().mean()
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize(device)
    if not layer.weight.bnb_quantized or not torch.isfinite(loss) or not torch.isfinite(values.grad).all():
        raise RuntimeError("CUDA NF4/8-bit optimizer probe failed")
    return {
        "kernel_loss": loss.item(),
        "optimizer_state_dtype": str(optimizer.state[adapter.weight]["state1"].dtype),
        "imports": [item.__name__ for item in (Accelerator, LoraConfig, Qwen3ForCausalLM, Trainer)],
    }


def quantiles(lengths):
    values = sorted(lengths)
    return {str(q): values[round(q * (len(values) - 1))] for q in (.5, .9, .95, .99, 1)}


def prepare_training(tokenizer, chats, config):
    started = time.perf_counter()
    examples = []
    statuses = defaultdict(Counter)
    raw_lengths = defaultdict(list)
    for chat in chats:
        encoded, status, full_length = encode_training(
            tokenizer, chat, config["max_length"], config["max_new_tokens"]
        )
        statuses[chat.vertical][status] += 1
        if full_length is not None:
            raw_lengths[chat.vertical].append(full_length)
        if encoded is not None:
            examples.append(encoded)
    if not examples:
        raise ValueError("No training examples fit the configured context")
    return examples, {
        "encoding_by_vertical": {name: dict(counts) for name, counts in statuses.items()},
        "raw_token_quantiles_by_vertical": {name: quantiles(rows) for name, rows in raw_lengths.items()},
        "raw_token_quantiles": quantiles([length for rows in raw_lengths.values() for length in rows]),
        "encoded_token_quantiles": quantiles([len(row["input_ids"]) for row in examples]),
        "tokenization_seconds": time.perf_counter() - started,
    }


def train(args, config, tokenizer, examples, model, device, dtype, torch, result):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainerCallback, TrainingArguments

    checkpointing = {"use_reentrant": False}
    model.config.use_cache = False
    model = get_peft_model(
        prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs=checkpointing),
        LoraConfig(
            task_type="CAUSAL_LM", r=config["rank"], lora_alpha=config["alpha"],
            lora_dropout=config["dropout"], target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            ],
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()
    result["parameters"] = {"trainable": trainable, "total": total}
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(examples):
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        length = max(len(example["input_ids"]) for example in examples)
        for example in examples:
            size = len(example["input_ids"])
            padding = length - size
            batch["input_ids"].append(example["input_ids"] + [pad_id] * padding)
            batch["attention_mask"].append([1] * size + [0] * padding)
            batch["labels"].append(example["labels"] + [-100] * padding)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}

    class StepTiming(TrainerCallback):
        def __init__(self):
            self.seconds = []
            self.skipped = 0

        def on_train_begin(self, args, state, control, **kwargs):
            self.initial_tokens = state.num_input_tokens_seen

        def on_step_begin(self, *args, **kwargs):
            torch.cuda.synchronize(device)
            self.started = time.perf_counter()

        def on_step_end(self, *args, optimizer, **kwargs):
            torch.cuda.synchronize(device)
            self.seconds.append(time.perf_counter() - self.started)
            self.skipped += int(getattr(optimizer, "step_was_skipped", False))

        def on_epoch_end(self, training_args, state, control, **kwargs):
            if args.steps < 0:
                control.should_save = True
            return control

    timer = StepTiming()
    is_bf16 = dtype == torch.bfloat16
    trainer = Trainer(
        model=model, train_dataset=examples, data_collator=collate, callbacks=[timer],
        args=TrainingArguments(
            output_dir=str(args.output), seed=config["seed"], bf16=is_bf16, fp16=not is_bf16,
            per_device_train_batch_size=config["batch_size"], gradient_checkpointing=True,
            gradient_checkpointing_kwargs=checkpointing, group_by_length=True,
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            learning_rate=config["learning_rate"], num_train_epochs=config["epochs"],
            max_steps=args.steps, warmup_ratio=.03, optim=config["optimizer"],
            save_steps=min(config["save_steps"], args.steps) if args.steps > 0 else config["save_steps"],
            save_total_limit=3, report_to=[], logging_steps=1, logging_nan_inf_filter=False,
            include_num_input_tokens_seen="all",
        ),
    )
    result["train"] = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None).metrics
    tokens_seen = trainer.state.num_input_tokens_seen - timer.initial_tokens
    result["steps"] = {
        "completed": len(timer.seconds),
        "global_step": trainer.state.global_step,
        "skipped_optimizer_steps": timer.skipped,
        "seconds_each": timer.seconds,
        "median_seconds_excluding_first": statistics.median(timer.seconds[1:] or timer.seconds),
        "input_tokens_seen": tokens_seen,
        "input_tokens_per_second": tokens_seen / sum(timer.seconds) if timer.seconds else 0,
    }
    if not math.isfinite(result["train"]["train_loss"]) or timer.skipped == len(timer.seconds):
        raise RuntimeError("Training did not produce finite optimizer updates")
    trainer.save_model(str(args.output / "adapter"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("probe", "profile", "train", "evaluate"))
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "published" / "qwen4b")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "qwen4b-train.json")
    parser.add_argument("--split", type=Path, default=ROOT / "work" / "split-42.json")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "work" / "qwen-train")
    parser.add_argument("--steps", type=int, default=20, help="Optimizer steps. Use -1 to train by epochs.")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--eval-fold", type=int, default=1, choices=range(5))
    args = parser.parse_args()
    if args.mode == "evaluate" and args.adapter is None:
        parser.error("--adapter is required for evaluate")
    if args.mode in {"profile", "train"} and args.eval_fold == 0:
        parser.error("Choose an inner fold for epoch and configuration selection")
    if args.mode == "train" and (args.steps < -1 or args.steps == 0):
        parser.error("--steps must be positive or -1")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.mode in {"probe", "train", "evaluate"}:
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            parser.error("Launch a separate Python process per GPU")

    started = time.perf_counter()
    if args.mode == "probe":
        import torch

        result = {"packages": {name: version(name) for name in PACKAGES}}
        device, dtype, result["gpu"] = select_cuda(torch, args.precision)
        result["probe"] = probe_cuda(torch, device, dtype)
        write_json(args.output / "probe.json", result)
        print(json.dumps(result, indent=2))
        return

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not all((args.model / name).is_file() for name in manifest["shards"]):
        parser.error("The downloaded snapshot is missing a weight file")
    if sha256(args.model / "tokenizer.json") != manifest["tokenizer_sha256"]:
        parser.error("The tokenizer differs from the verified snapshot")

    from transformers import AutoTokenizer

    config = json.loads(args.config.read_text(encoding="utf-8"))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    if split["train_sha256"] != sha256(args.data_dir / "train.csv"):
        raise ValueError("train.csv has changed since splitting")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    if tokenizer.eos_token_id is None or not tokenizer.chat_template:
        raise ValueError("The tokenizer must provide an EOS token and the Qwen chat template")
    development = [key for fold in split["inner_folds"] for key in fold]
    evaluation_ids = split["holdout"] if args.eval_fold == 0 else split["inner_folds"][args.eval_fold - 1]
    evaluation_set = set(evaluation_ids)
    needed = evaluation_set if args.mode == "evaluate" else set(development) - evaluation_set
    indexed = {chat.chat_id: chat for chat in load_chats("train", args.data_dir, selected_ids=needed)}
    result = {
        "config": config, "split_sha256": sha256(args.split),
        "train_sha256": split["train_sha256"], "snapshot_name": args.model.resolve().name,
        "model_id": manifest["model_id"], "expected_revision": manifest["revision"],
        "checkpoint": str(args.adapter or args.resume) if args.adapter or args.resume else None,
        "steps_limit": args.steps, "eval_fold": args.eval_fold,
    }
    if args.mode in {"profile", "train"}:
        examples, profile = prepare_training(
            tokenizer, (indexed[key] for key in development if key not in evaluation_set), config
        )
        result.update(profile)
        if args.mode == "profile":
            write_json(args.output / "profile.json", result)
            print(json.dumps(result, indent=2))
            return

    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig, set_seed

    result["packages"] = {name: version(name) for name in PACKAGES}
    device, dtype, result["gpu"] = select_cuda(torch, args.precision)
    set_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats(device)
    model_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=dtype, device_map={"": device.index}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
    )
    torch.cuda.synchronize(device)
    result["model_load_seconds"] = time.perf_counter() - model_start
    if args.mode == "train":
        train(args, config, tokenizer, examples, model, device, dtype, torch, result)
    else:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True).eval()
        predictions = {}
        raw_predictions = {}
        chats = [indexed[key] for key in evaluation_ids]
        configured_eos = model.generation_config.eos_token_id
        stop_ids = configured_eos if isinstance(configured_eos, list) else [configured_eos]
        stop_ids = list(dict.fromkeys(value for value in [*stop_ids, tokenizer.eos_token_id] if value is not None))
        generation = GenerationConfig(
            do_sample=False, max_new_tokens=config["max_new_tokens"],
            eos_token_id=stop_ids, pad_token_id=tokenizer.eos_token_id,
        )
        with torch.inference_mode():
            for index, chat in enumerate(chats):
                if index % 100 == 0:
                    print(f"Evaluation {index}/{len(chats)}", flush=True)
                tokens, retained, _ = encode_prompt(
                    tokenizer, chat, config["max_length"] - config["max_new_tokens"]
                )
                input_ids = torch.tensor([tokens], device=device)
                output = model.generate(
                    input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                    generation_config=generation,
                )
                raw = tokenizer.decode(
                    output[0, len(tokens):], skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                raw_predictions[chat.chat_id] = raw
                predictions[chat.chat_id] = guarded_answer(chat, raw, retained)
        validate_submission(chats, predictions)
        write_json(args.output / "predictions_raw.json", raw_predictions)
        write_json(args.output / "predictions.json", predictions)
        result["metrics"] = evaluate(chats, predictions)
    result["seconds"] = time.perf_counter() - started
    result["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    result["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
    write_json(args.output / f"{args.mode}.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
