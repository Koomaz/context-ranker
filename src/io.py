import json
from pathlib import Path

from src.data import sha256

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_bytes())


def read_scores(path):
    rows = {}
    with Path(path).open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["chat_id"]
            if not isinstance(key, str) or key in rows:
                raise ValueError(f"{path}: invalid or repeated ID")
            rows[key] = row
    return rows


def verify_assets(directory):
    manifest = read_json(directory / "manifest.json")
    for relative, expected in manifest["files"].items():
        path = directory / relative
        if not path.is_file() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Missing or modified artifact: {relative}")
