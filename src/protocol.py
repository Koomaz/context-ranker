import hashlib
import json

from src.candidates import chat_candidates
from src.data import NONE, load_chats, sha256, validate_submission, write_json
from src.io import ROOT, read_json


PROTOCOL = ROOT / "configs/splits.json"
PARTS = ("train", "checkpoint", "dev", "closed", "holdout", "val", "test")


def original_data(data):
    protocol = read_json(PROTOCOL)
    for split, expected in protocol["dataset_sha256"].items():
        if sha256(data / f"{split}.csv") != expected:
            raise ValueError(f"{split}.csv differs from the original release")
    return protocol


def select_parts(data, names):
    protocol = original_data(data)
    needs_train = any(name not in ("val", "test") for name in names)
    train = load_chats("train", data) if needs_train else None
    result = {}
    for name in names:
        if name in ("val", "test"):
            result[name] = load_chats(name, data)
        else:
            result[name] = [train[i] for i in protocol["parts"][name]]
    return result


def materialize_split(data, out, *, rederive=False):
    protocol = original_data(data)
    train = load_chats("train", data)
    ids = lambda positions: [train[i].chat_id for i in positions]
    split = {"seed": protocol["seed"], "train_sha256": protocol["dataset_sha256"]["train"],
             "val_sha256": protocol["dataset_sha256"]["val"], "holdout": ids(protocol["holdout"]),
             "inner_folds": [ids(x) for x in protocol["folds"]],
             "excluded_val_overlap": ids(protocol["excluded_val_overlap"]), "group_count": protocol["group_count"]}
    if rederive:
        from src.splits import make_split

        measured = make_split(train, load_chats("val", data), data / "train.csv", data / "val.csv")
        if measured != split:
            raise ValueError("Current group splitter did not reproduce the archived assignment")
    payload = (json.dumps(split, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    archived = [body for body in (payload, payload.replace(b"\n", b"\r\n"))
                if hashlib.sha256(body).hexdigest() == protocol["source_split_sha256"]]
    if not archived:
        raise ValueError("Materialized Qwen split differs from the archived file")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(archived[0])
    return split


def roberta_inputs(data, qwen, out, parts):
    protocol = original_data(data)
    ordered_groups = {i: [protocol["groups"][str(pos)] for pos in positions]
                      for i, positions in protocol["parts"].items()}
    ordered_groups.update(protocol["external_groups"])
    groups = {name: set(values) for name, values in ordered_groups.items()}
    for validation in ("train", "checkpoint"):
        if any(groups[validation] & current for name, current in groups.items() if name != validation):
            raise ValueError("Overlapping train/checkpoint groups")
    subsets = select_parts(data, parts)
    for part, chats in subsets.items():
        if part in ("train", "checkpoint"):
            votes = []
        else:
            votes = [read_json(qwen / name / part / "predictions.json") for name in ("qwen4b", "qwen8b")]
            for vote in votes:
                validate_submission(chats, vote)
        rows = []
        for chat, group in zip(chats, ordered_groups[part], strict=True):
            picks = {NONE}
            picks.update(c.text for c in chat_candidates(chat) if c.text == c.text.strip() and not c.text.endswith("?"))
            picks.update(vote[chat.chat_id] for vote in votes)
            row = {"id": chat.chat_id, "vertical": chat.vertical,
                   "messages": [[m.seller, m.text] for m in chat.messages], "group": group,
                   "candidates": sorted(picks)}
            if chat.target is not None:
                row["target"] = chat.target
            rows.append(row)
        out.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        (out / f"{part}.json").write_bytes(payload)
