import argparse
import json
from pathlib import Path

from src.candidate_scoring import PROMPT_LIMIT, prepare_prompt
from src.data import sha256, validate_submission, write_json
from src.io import ROOT, read_json
from src.protocol import select_parts
from src.qwen_scoring import candidate_union, model_for_scoring, model_scores, watch_greedy, with_oom_retry
from src.sft import encode_prompt, guarded_answer


def download(name):
    from huggingface_hub import snapshot_download

    snapshot = read_json(ROOT / "configs" / f"{name}-snapshot.json")
    inventory = read_json(ROOT / "configs" / f"{name}-inventory.json")
    root = Path(snapshot_download(snapshot["model_id"], revision=snapshot["revision"],
                                  allow_patterns=list(inventory["files"]), max_workers=3))
    if root.name != snapshot["revision"] or sha256(root / "tokenizer.json") != snapshot["tokenizer_sha256"]:
        raise ValueError("Pinned Qwen revision or tokenizer differs")
    for name, size in inventory["files"].items():
        item = root / name
        if not item.is_file() or (size is not None and item.stat().st_size != size):
            raise ValueError(f"Incomplete snapshot: {name}")
    return root


def greedy_predictions(model, tok, torch, device, parts, dest):
    from transformers import GenerationConfig

    audit = watch_greedy(model.get_base_model())
    eos = model.generation_config.eos_token_id
    stop = list(dict.fromkeys(i for i in [*(eos if isinstance(eos, list) else [eos]), tok.eos_token_id]
                              if i is not None))
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=40, eos_token_id=stop,
                              pad_token_id=tok.eos_token_id)
    for part, chats in parts.items():
        out = {}
        previous = audit["calls"]
        for number, chat in enumerate(chats, 1):
            tokens, kept, _ = encode_prompt(tok, chat, PROMPT_LIMIT)
            ids = torch.tensor([tokens], device=device)
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config,
                                    use_model_defaults=True, do_sample=False, num_beams=1)
            if audit["calls"] != previous + number:
                raise RuntimeError("The effective greedy configuration was not verified")
            text = tok.decode(output[0, len(tokens):], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            out[chat.chat_id] = guarded_answer(chat, text, kept)
            if number % 100 == 0:
                print(f"{part}: greedy {number}/{len(chats)}", flush=True)
        validate_submission(chats, out)
        write_json(dest / part / "predictions.json", out)
        write_json(dest / part / "greedy-audit.json", dict(audit, calls=audit["calls"] - previous))


def score_candidates(model, tok, torch, device, parts, root, name):
    batch = 2
    for part, chats in parts.items():
        first, second = [read_json(root / model_name / part / "predictions.json")
                         for model_name in ("qwen4b", "qwen8b")]
        for p in (first, second):
            validate_submission(chats, p)
        target = root / name / part / "scores.jsonl"
        temp = target.with_suffix(".partial")
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            for number, chat in enumerate(chats, 1):
                key = chat.chat_id
                options = candidate_union(chat.messages, first[key], second[key])
                tokens, full, rows = prepare_prompt(tok, chat.vertical, chat.messages, options)
                limit = min(PROMPT_LIMIT, 1536 - max(r["tokens_with_eos"] for r in rows))
                if len(tokens) > limit:
                    tokens, full, rows = prepare_prompt(tok, chat.vertical, chat.messages, options, prompt_limit=limit)
                responses = [r["token_ids"] for r in rows]
                sums, batch = with_oom_retry(torch, lambda size: model_scores(
                    model, tokens, responses, device, size, cached=True), batch)
                for row, score in zip(rows, sums, strict=True):
                    row["sum_logp"] = score
                record = {"chat_id": key, "vertical": chat.vertical, "prompt_tokens": len(tokens),
                          "original_prompt_tokens": full, "candidates": rows}
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                if number % 100 == 0:
                    print(f"{part}: scoring {number}/{len(chats)}", flush=True)
        temp.replace(target)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("download", "greedy", "score"))
    p.add_argument("--name", choices=("qwen4b", "qwen8b"), required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--artifacts", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--parts", nargs="+", default=["test"])
    args = p.parse_args()
    base = download(args.name)
    if args.stage == "download":
        print(base)
        return
    model, tokenizer, torch, device, runtime = model_for_scoring(base, args.artifacts / args.name)
    sections = select_parts(args.data, args.parts)
    print(runtime, flush=True)
    with torch.inference_mode():
        if args.stage == "greedy":
            greedy_predictions(model, tokenizer, torch, device, sections, args.out / args.name)
        else:
            score_candidates(model, tokenizer, torch, device, sections, args.out, args.name)


if __name__ == "__main__":
    main()
