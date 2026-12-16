import argparse
import gc
import importlib.metadata
import json
import math
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel, RobertaTokenizerFast, get_linear_schedule_with_warmup

from src.data import NONE, sha256, validate_submission, write_json
from src.metrics import evaluate
from v3_02_data import PARTS, REVISION, row_chat
from v3_04_spans import batch_tensors, infer, prepare

SEED = 42
LENGTH = 512
MAX_EPOCHS = 4
TARGET_BATCH = 24
BACKBONE_LR = 1.2e-5
HEAD_LR = 8e-5


def positions(mask, padding_idx):
    flags = mask.long()
    return flags.cumsum(1) * flags + padding_idx


def tokenizer_from_snapshot(path):
    vocabulary = json.loads((path / "vocab.json").read_bytes())
    special = {"pad_token": "<pad>", "bos_token": "<s>", "cls_token": "<s>", "eos_token": "</s>",
               "sep_token": "</s>", "unk_token": "<unk>", "mask_token": "<mask>"}
    tokenizer = RobertaTokenizerFast(vocab_file=str(path / "vocab.json"), merges_file=str(path / "merges.txt"),
                                     add_prefix_space=True, trim_offsets=True, model_max_length=LENGTH, **special)
    if any(getattr(tokenizer, name + "_id") != vocabulary[token] for name, token in special.items()):
        raise ValueError("Special token IDs differ from the pinned vocabulary")
    if len(tokenizer) != len(vocabulary) or tokenizer.pad_token_id == tokenizer.bos_token_id:
        raise ValueError("The tokenizer changed vocabulary or conflates BOS and padding")
    return tokenizer


class Model(torch.nn.Module):
    def __init__(self, path, task, tok, checkpointing):
        super().__init__()
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        published_position_pad = config.pad_token_id
        config.pad_token_id = tok.pad_token_id
        config.bos_token_id, config.eos_token_id = tok.bos_token_id, tok.eos_token_id
        self.encoder = AutoModel.from_pretrained(path, config=config, local_files_only=True, trust_remote_code=False,
                                                 use_safetensors=False, add_pooling_layer=False,
                                                 attn_implementation="sdpa")
        if len(self.encoder.encoder.layer) != 24 or not all(p.requires_grad for p in self.encoder.parameters()):
            raise RuntimeError("Expected 24 fully trainable encoder layers")
        embeddings = self.encoder.embeddings
        candidates = sorted({published_position_pad, tok.pad_token_id})
        self.position_rows = {i: float(embeddings.position_embeddings.weight[i].detach().abs().max()) for i in candidates}
        zero = [i for i in candidates if self.position_rows[i] <= 1e-8]
        self.position_pad = zero[0] if len(zero) == 1 else published_position_pad
        embeddings.position_embeddings.padding_idx = self.position_pad
        # Always pass explicit position_ids, with the position offset separate from the vocabulary pad ID.
        config.position_padding_idx = self.position_pad
        embeddings.padding_idx = self.position_pad
        if embeddings.word_embeddings.padding_idx != tok.pad_token_id or self.position_pad + LENGTH >= config.max_position_embeddings:
            raise RuntimeError("Word-padding or 512-token positional range is invalid")
        if checkpointing:
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        hidden = config.hidden_size
        self.head = (torch.nn.Linear(hidden, 2) if task == "qa" else
                     torch.nn.Sequential(torch.nn.Linear(3 * hidden, 256), torch.nn.GELU(),
                                         torch.nn.Dropout(.10), torch.nn.Linear(256, 1)))
        self.task = task

    def forward(self, ids, mask, batch):
        states = self.encoder(input_ids=ids, attention_mask=mask,
                              position_ids=positions(mask, self.position_pad)).last_hidden_state
        if self.task == "qa":
            scores = self.head(states).float()
            return [scores[i, :len(window["ids"])] for i, window in enumerate(batch)]
        result = []
        for i, window in enumerate(batch):
            pairs = [(0, 0), *((a, b) for _, a, b in window["spans"])]
            a, b = torch.tensor(pairs, device=ids.device).T
            cls = states[i, 0].unsqueeze(0).expand(len(pairs), -1)
            result.append(self.head(torch.cat((cls, states[i, a], states[i, b]), dim=-1)).float().flatten())
        return result


@torch.inference_mode()
def check_padding(model, tok):
    model.eval()
    token = tok(" цена", add_special_tokens=False)["input_ids"][0]
    samples = [{"ids": [tok.cls_token_id, *([token] * 510), tok.sep_token_id], "spans": []},
               {"ids": [tok.cls_token_id, token, tok.sep_token_id], "spans": []}]
    ids, mask = batch_tensors(samples, tok.pad_token_id)
    pos = positions(mask, model.position_pad)
    if (ids.shape != (2, LENGTH) or mask.sum(1).tolist() != [512, 3]
            or not torch.equal(ids.eq(tok.pad_token_id), mask.eq(0))
            or pos[0, 0].item() != model.position_pad + 1 or pos[0, -1].item() != model.position_pad + 512
            or not torch.all(pos[1, 3:] == model.position_pad)):
        raise RuntimeError("Padding/mask/position test failed")
    with torch.autocast("cuda", dtype=torch.float16):
        outputs = model(ids, mask, samples)
        short_ids, short_mask = batch_tensors(samples[1:], tok.pad_token_id)
        alone = model(short_ids, short_mask, samples[1:])[0]
    if any(not torch.isfinite(x).all() for x in outputs) or not torch.isfinite(alone).all():
        raise FloatingPointError("Non-finite 512-token padding test")
    delta = float((outputs[1] - alone).abs().max())
    if delta > .15:
        raise ValueError(f"Right padding changed the short prediction: {delta}")
    return {"pad_token_id": tok.pad_token_id, "bos_token_id": tok.bos_token_id,
            "word_embedding_padding_idx": model.encoder.embeddings.word_embeddings.padding_idx,
            "position_embedding_padding_idx": model.position_pad, "position_row_abs_max": model.position_rows,
            "full_position_min_max": [int(pos[0, 0]), int(pos[0, -1])],
            "short_with_vs_without_full_padding_max_delta": delta}


def training_loss(task, windows, output):
    values = []
    for window, logits in zip(windows, output, strict=True):
        gold = window["row"]["target"]
        if task == "qa":
            legal = torch.tensor([j == 0 or off is not None for j, off in enumerate(window["offsets"])],
                                 device=logits.device)
            logp = logits.masked_fill(~legal[:, None], -1e4).log_softmax(dim=0)
            pairs = sorted({(a, b) for name, a, b in window["spans"] if name == gold}) or [(0, 0)]
            a, b = torch.tensor(pairs, device=logits.device).T
            loss = -torch.logsumexp(logp[a, 0] + logp[b, 1], dim=0)
        else:
            names = {NONE: [0]}
            for i, (name, _, _) in enumerate(window["spans"], 1):
                names.setdefault(name, []).append(i)
            grouped = torch.stack([logits[indices].max() for indices in names.values()])
            target = list(names).index(gold if gold in names else NONE)
            loss = -grouped.log_softmax(dim=0)[target]
        values.append(loss)
    return torch.stack(values).mean()


def epoch_order(windows, batch, seed):
    rng = random.Random(seed)
    shuffled = list(windows)
    rng.shuffle(shuffled)
    bucket = batch * 32
    packs = []
    for start in range(0, len(shuffled), bucket):
        group = sorted(shuffled[start:start + bucket], key=lambda win: len(win["ids"]))
        packs.extend(group[k:k + batch] for k in range(0, len(group), batch))
    rng.shuffle(packs)
    return packs


def optimizer_for(model):
    return torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": BACKBONE_LR},
                              {"params": model.head.parameters(), "lr": HEAD_LR}], weight_decay=.01, fused=True)


class BudgetExceeded(Exception):
    pass


def train_epoch(model, packs, tok, optimizer, scaler, scheduler, accum, deadline, label):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    start = time.monotonic()
    mean_total = 0.
    seen = 0
    updates = skipped = streak = 0
    for k, windows in enumerate(packs, 1):
        if time.time() >= deadline:
            raise BudgetExceeded(label)
        ids, mask = batch_tensors(windows, tok.pad_token_id)
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(ids, mask, windows)
        loss = training_loss(model.task, windows, outputs)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"{label}: non-finite loss")
        window_group = packs[(k - 1) // accum * accum:((k - 1) // accum + 1) * accum]
        total_rows = sum(len(pack) for pack in window_group)
        scaler.scale(loss * (len(windows) / total_rows)).backward()
        mean_total += float(loss.detach()) * len(windows)
        seen += len(windows)
        if k % accum and k != len(packs):
            continue
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if bool(torch.isfinite(norm)):
            scaler.step(optimizer)
            scheduler.step()
            updates += 1
            streak = 0
        else:
            skipped += 1
            streak += 1
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if streak >= 5:
            raise FloatingPointError(f"{label}: repeated skipped optimizer steps")
        if k == len(packs) or (updates + skipped) % 25 == 1:
            elapsed = max(.01, time.monotonic() - start)
            print(f"{label} batches {k}/{len(packs)} loss={mean_total/seen:.5f} windows/s={seen/elapsed:.2f} "
                  f"ETA_s={elapsed*(len(packs)/k-1):.0f} skipped={skipped} "
                  f"peak_MiB={torch.cuda.max_memory_reserved()/2**20:.0f}", flush=True)
    if updates == 0:
        raise FloatingPointError(f"{label}: no optimizer update")
    return {"loss": mean_total / seen, "windows": seen, "seconds": time.monotonic() - start,
            "updates": updates, "skipped_updates": skipped,
            "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20,
            "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20}


def seed():
    random.seed(SEED)
    torch.manual_seed(SEED)


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def pilot(args, tok, train, calibration, calibration_rows, batch, checkpointing):
    seed()
    torch.cuda.reset_peak_memory_stats()
    model = Model(args.model, args.task, tok, checkpointing).cuda()
    padding = check_padding(model, tok)
    optimizer = optimizer_for(model)
    accum = math.ceil(TARGET_BATCH / batch)
    # Longest inputs exercise the worst VRAM case.
    longest = sorted(train, key=lambda w: -len(w["ids"]))[:batch * accum * 2]
    packs = [longest[i:i + batch] for i in range(0, len(longest), batch)]
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, 2)
    stats = train_epoch(model, packs, tok, optimizer, torch.amp.GradScaler("cuda", init_scale=1024),
                        scheduler, accum, args.deadline, "pilot")
    started = time.monotonic()
    infer(model, args.task, calibration, calibration_rows, tok.pad_token_id, batch, "pilot-infer")
    stats["inference_windows_s"] = len(calibration) / max(.05, time.monotonic() - started)
    stats["batch"] = batch
    stats["checkpointing"] = checkpointing
    stats["padding"] = padding
    return stats


def is_better(score, best):
    return best is None or score > best


def save_checkpoint(model, args, epoch, metrics, batch):
    path = args.weights / "model.safetensors"
    temp = args.weights / "model.safetensors.partial"
    # Mixed precision is used for compute. Serialize the FP32 master parameters.
    save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}, temp)
    temp.replace(path)
    write_json(args.weights / "checkpoint.json", {"epoch": epoch, "macro_f1": metrics["macro_f1"], "batch": batch,
                                                   "sha256": sha256(path), "task": args.task})
    return path


def train(args, tok, rows, payload, checkpoint, options):
    history = []
    reason = "FP16 OOM fallbacks exhausted"
    for batch, checkpointing in options:
        try:
            return train_attempt(args, tok, rows, payload, checkpoint, batch, checkpointing, history)
        except torch.cuda.OutOfMemoryError:
            print(f"OOM with microbatch {batch}, checkpointing={checkpointing}", flush=True)
            history.append({"batch": batch, "gradient_checkpointing": checkpointing, "status": "oom"})
            write_json(args.out / "attempts.json", history)
        except (BudgetExceeded, FloatingPointError) as error:
            reason = str(error)
            break
        cleanup()
    cleanup()
    metadata = args.weights / "checkpoint.json"
    if not metadata.is_file():
        raise RuntimeError(reason)
    checkpoint_metadata = json.loads(metadata.read_bytes())
    weights = args.weights / "model.safetensors"
    if checkpoint_metadata["sha256"] != sha256(weights):
        raise ValueError("The previous complete checkpoint was modified")
    model = Model(args.model, args.task, tok, False).cuda()
    model.load_state_dict(load_file(weights), strict=True)
    write_json(args.out / "best-checkpoint.json", checkpoint_metadata)
    recovered = {"task": args.task, "revision": REVISION, "seed": SEED, "layers": 24, "embeddings": True,
                 "length": LENGTH, "batch": 1, "selected_epoch": checkpoint_metadata["epoch"],
                 "backbone_lr": BACKBONE_LR, "head_lr": HEAD_LR, "attempts": history,
                 "recovered_previous_checkpoint": reason}
    print(f"Recovered prior best checkpoint for inference: {reason}", flush=True)
    return model, recovered


def train_attempt(args, tok, rows, payload, checkpoint, batch, checkpointing, attempts):
    probe_rows = payload["checkpoint"][:64]
    probe, _ = prepare(probe_rows, tok, LENGTH, args.task)
    pilot_stats = pilot(args, tok, rows, probe, probe_rows, batch, checkpointing)
    cleanup()
    write_json(args.out / "pilot.json", pilot_stats)
    extra_rows = sum(len(payload[p]) for p in PARTS if p != "train")
    inference_speed = pilot_stats["inference_windows_s"]
    infer_reserve = max(25 * 60, extra_rows * 1.45 / inference_speed * 1.65 + 180)
    epoch_estimate = (len(rows) * pilot_stats["seconds"] / pilot_stats["windows"] * 1.15
                      + len(checkpoint) / inference_speed * 1.4 + 75)
    planned = min(MAX_EPOCHS, max(0, int((args.deadline - time.time() - infer_reserve) / epoch_estimate)))
    if planned == 0:
        raise BudgetExceeded("No room for an epoch after reserving inference and packaging")
    seed()
    model = Model(args.model, args.task, tok, checkpointing).cuda()
    optimizer = optimizer_for(model)
    accum = math.ceil(TARGET_BATCH / batch)
    updates = math.ceil(math.ceil(len(rows) / batch) / accum) * planned
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, round(.06 * updates)), updates)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    stats = {"task": args.task, "revision": REVISION, "seed": SEED, "length": LENGTH, "batch": batch,
             "accumulation": accum, "gradient_checkpointing": checkpointing, "layers": 24, "embeddings": True,
             "planned_epochs": planned, "inference_reserve_seconds": infer_reserve,
             "backbone_lr": BACKBONE_LR, "head_lr": HEAD_LR, "padding": pilot_stats["padding"]}
    print(f"Plan: {planned} epochs, epoch ETA {epoch_estimate/60:.1f}m, reserve {infer_reserve/60:.1f}m", flush=True)
    model.encoder.config.save_pretrained(args.out / "model")
    write_json(args.out / "model" / "head.json", {"task": args.task, "type": "linear-start-end" if args.task == "qa"
                                                  else "CLS/start/end MLP 256", "margin_threshold": 0.})
    tok.save_pretrained(args.out / "tokenizer")
    if (args.weights / "checkpoint.json").exists():
        prior = json.loads((args.weights / "checkpoint.json").read_bytes())
        best, selected = prior["macro_f1"], prior["epoch"]
        saved = args.weights / "model.safetensors"
    else:
        best = selected = saved = None
    history_path = args.out / "epochs.json"
    history = json.loads(history_path.read_bytes()) if history_path.exists() else []
    train_deadline = args.deadline - infer_reserve
    for epoch in range(1, planned + 1):
        if time.time() + epoch_estimate > train_deadline and (saved is not None or epoch > 1):
            stats["early_stop"] = "remaining training time is shorter than one full epoch"
            break
        tick = time.monotonic()
        try:
            packs = epoch_order(rows, batch, SEED + epoch)
            record = train_epoch(model, packs, tok, optimizer, scaler, scheduler, accum, train_deadline, f"epoch {epoch}")
            valid_rows = payload["checkpoint"]
            answer, _ = infer(model, args.task, checkpoint, valid_rows, tok.pad_token_id, batch, "checkpoint")
        except BudgetExceeded:
            stats["early_stop"] = "discarded incomplete epoch at inference reserve"
            break
        chats = [row_chat(row) for row in valid_rows]
        validate_submission(chats, answer)
        metrics = evaluate(chats, answer)
        if is_better(metrics["macro_f1"], best):
            saved = save_checkpoint(model, args, epoch, metrics, batch)
            best, selected = metrics["macro_f1"], epoch
        record.update(epoch=epoch, batch=batch, checkpoint_metrics=metrics, total_seconds=time.monotonic() - tick)
        history.append(record)
        write_json(history_path, history)
        print(f"epoch {epoch}: checkpoint Macro-F1 {metrics['macro_f1']:.5f}; best epoch {selected}", flush=True)
        epoch_estimate = 1.12 * record["total_seconds"] + 20
    if saved is None:
        raise BudgetExceeded("No completed checkpoint before the inference reserve")
    model.load_state_dict(load_file(saved), strict=True)
    checkpoint_metadata = json.loads((args.weights / "checkpoint.json").read_bytes())
    config_dir = args.out / "model"
    model.encoder.config.save_pretrained(config_dir)
    write_json(args.out / "best-checkpoint.json", checkpoint_metadata)
    stats.update(selected_epoch=selected, completed_epoch_records=len(history),
                 best_checkpoint_macro_f1=best, attempts=attempts)
    return model, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("qa", "rank"), required=True)
    for name in ("model", "data", "out", "weights"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Requires one visible Tesla T4")
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    args.weights.mkdir(parents=True, exist_ok=True)
    tok = tokenizer_from_snapshot(args.model)
    payload = {p: json.loads((args.data / f"{p}.json").read_bytes()) for p in PARTS}
    train_rows, skipped = prepare(payload["train"], tok, LENGTH, args.task, training=True)
    if args.task == "rank":
        train_rows = [w for w in train_rows if w["spans"]]
    checkpoint, _ = prepare(payload["checkpoint"], tok, LENGTH, args.task)
    model, stats = train(args, tok, train_rows, payload, checkpoint, [(8, False), (4, True), (2, True), (1, True)])
    stats.update(unrepresentable_training_dialogues=skipped, train_windows=len(train_rows),
                 packages={p: importlib.metadata.version(p) for p in ("torch", "transformers", "tokenizers", "safetensors")})
    write_json(args.out / "training.json", stats)
    for part in PARTS[1:]:
        if time.time() > args.deadline:
            raise BudgetExceeded(f"Inference budget exhausted before {part}")
        rows = payload[part]
        windows, _ = prepare(rows, tok, LENGTH, args.task)
        batch = stats["batch"]
        while True:
            try:
                answers, scores = infer(model, args.task, windows, rows, tok.pad_token_id, batch, part)
                break
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
            batch //= 2
            cleanup()
        dest = args.out / part
        chats = [row_chat(row) for row in rows]
        validate_submission(chats, answers)
        write_json(dest / "predictions.json", answers)
        with (dest / "scores.jsonl").open("w", encoding="utf-8") as stream:
            for row in scores:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        if part != "test":
            metrics = evaluate(chats, answers)
            write_json(dest / "metrics.json", metrics)
            print(f"{part}: Macro-F1 {metrics['macro_f1']:.5f}", flush=True)
        write_json(dest / "manifest.json", {"rows": len(rows), "windows": len(windows), "batch": batch,
                                             "input_sha256": sha256(args.data / f"{part}.json"),
                                             "scores_sha256": sha256(dest / "scores.jsonl"),
                                             "predictions_sha256": sha256(dest / "predictions.json")})
    write_json(args.out / "timing.json", {"seconds": time.monotonic() - started,
                                          "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20})


if __name__ == "__main__":
    main()
