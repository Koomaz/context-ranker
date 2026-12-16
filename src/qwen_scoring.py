import gc
import os
from importlib.metadata import version

from src.data import NONE
from src.candidate_scoring import build_candidates, make_prefix_cache, score_batch


def candidate_union(messages, instruct, eight):
    rows = build_candidates(messages, instruct, eight, NONE)
    rename = {"r32": "instruct", "r16": "8b"}
    for row in rows:
        row["sources"] = sorted(rename.get(source, source) for source in row["sources"])
        row["main"] = True
    return rows


def model_for_scoring(path, adapter):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Make exactly one GPU visible")
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tokenizer.eos_token_id is None or not tokenizer.chat_template:
        raise ValueError("Missing chat template or EOS")
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True,
                                               bnb_4bit_compute_dtype=torch.float16),
    )
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False).eval()
    versions = {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")}
    runtime = {"packages": versions, "gpu": torch.cuda.get_device_name(device),
               "precision": "NF4/FP16, FP32 log-softmax"}
    return model, tokenizer, torch, device, runtime


def with_oom_retry(torch, fn, batch):
    while True:
        try:
            return fn(batch), batch
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        batch = max(1, batch // 2)
        print(f"OOM: retry with microbatch {batch}", flush=True)


def model_scores(model, prompt, responses, device, batch, *, cached):
    cache = make_prefix_cache(model, prompt, device) if cached else None
    return [value for index in range(0, len(responses), batch)
            for value in score_batch(model, prompt, responses[index:index + batch], device, prefix_cache=cache)]


def watch_greedy(base_model):
    """Проверяет настройки после применения параметров generate()."""
    audit = {"calls": 0}
    original = base_model._prepare_generation_config

    def checked(*args, **kwargs):
        config, model_kwargs = original(*args, **kwargs)
        mode = config.get_generation_mode().value
        if config.do_sample is not False or config.num_beams != 1 or mode != "greedy_search":
            raise RuntimeError(f"Unexpected effective generation mode: {mode}, "
                               f"do_sample={config.do_sample}, num_beams={config.num_beams}")
        audit["calls"] += 1
        audit.update(mode=mode, do_sample=config.do_sample, num_beams=config.num_beams)
        if audit["calls"] == 1:
            print(f"Verified effective generation: {audit}", flush=True)
        return config, model_kwargs

    base_model._prepare_generation_config = checked
    return audit
