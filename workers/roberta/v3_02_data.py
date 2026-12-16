import re
from pathlib import Path

from src.data import NONE, Chat, Message

MODEL_ID = "ai-forever/ruRoberta-large"
REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"
SNAPSHOT = ("config.json", "vocab.json", "merges.txt", "pytorch_model.bin")
PARTS = ("train", "checkpoint", "dev", "closed", "holdout", "val", "test")


def quote_spans(chat, value):
    if not value or value == NONE:
        return []
    return [(i, m.start(), m.start() + len(value)) for i, message in enumerate(chat.messages)
            if not message.seller for m in re.finditer(rf"(?={re.escape(value)})", message.text)]


def row_chat(row):
    return Chat(row["id"], row["vertical"], tuple(Message(*message) for message in row["messages"]),
                row.get("target"))


def validate_rows(payload, split):
    all_ids = set()
    groups = {}
    for part in PARTS:
        rows = payload[part]
        if not rows or len(rows) != split["counts"][part]:
            raise ValueError(f"{part}: unexpected row count")
        ids = {row["id"] for row in rows}
        if len(ids) != len(rows) or ids & all_ids or set(split["memberships"][part]) != ids:
            raise ValueError(f"{part}: invalid or overlapping row IDs")
        all_ids.update(ids)
        groups[part] = {row["group"] for row in rows}
        for row in rows:
            if (("target" in row) != (part != "test")
                    or NONE not in row["candidates"]):
                raise ValueError(f"{part}: invalid schema")
    for part in PARTS[1:]:
        if groups["train"] & groups[part]:
            raise ValueError(f"Training groups overlap {part}")
    for part in PARTS[2:]:
        if groups["checkpoint"] & groups[part]:
            raise ValueError(f"Checkpoint selection groups overlap {part}")
