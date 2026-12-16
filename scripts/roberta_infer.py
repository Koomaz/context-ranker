import argparse
import gc
import json
import sys
from pathlib import Path

from src.data import validate_submission, write_json
from src.io import ROOT, read_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=("qa", "rank"), required=True)
    for key in ("snapshot", "weights", "data", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--parts", nargs="+", required=True)
    a = p.parse_args()
    sys.path.insert(0, str(ROOT / "workers/roberta"))
    import torch
    from safetensors.torch import load_file
    from v3_02_data import row_chat
    from v3_04_worker import Model, tokenizer_from_snapshot
    from v3_04_spans import infer, prepare

    cfg = read_json(ROOT / "configs/final.json")["models"]["roberta"]
    tokenizer = tokenizer_from_snapshot(a.snapshot)
    model = Model(a.snapshot, a.task, tokenizer, False)
    model.load_state_dict(load_file(a.weights), strict=True)
    model = model.cuda().eval()
    if tokenizer.pad_token_id != cfg["pad"] or model.position_pad != cfg["position_padding_idx"]:
        raise ValueError("Archived ruRoBERTa padding convention differs")
    batch = cfg["batch"]
    for part in a.parts:
        rows = read_json(a.data / f"{part}.json")
        windows, _ = prepare(rows, tokenizer, cfg["length"], a.task)
        while True:
            try:
                pred, scores = infer(model, a.task, windows, rows, tokenizer.pad_token_id, batch, part)
                break
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
            batch //= 2
            gc.collect()
            torch.cuda.empty_cache()
        chats = [row_chat(row) for row in rows]
        validate_submission(chats, pred)
        d = a.out / part
        write_json(d / "predictions.json", pred)
        with (d / "scores.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for record in scores:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
