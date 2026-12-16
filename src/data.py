import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
SIZES = {"train": 19876, "val": 3621, "test": 3349}


@dataclass(frozen=True)
class Message:
    seller: bool
    text: str


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str | None = None


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_chats(split, data_dir=DATA, *, raw_train=False, selected_ids=None):
    path = Path(data_dir) / f"{split}.csv"
    fields = ["chat_id", "vertical", "payload"]
    if split != "test":
        fields.append("target")
    seen = set()
    chats = []
    row_count = 0
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f"{split}: unexpected CSV header")
        for index, row in enumerate(reader, 2):
            row_count += 1
            if selected_ids is not None and row["chat_id"] not in selected_ids:
                continue
            chat_id, vertical = row["chat_id"], row["vertical"]
            if (None in row or not chat_id or vertical not in VERTICALS
                    or (split != "train" and chat_id in seen)):
                raise ValueError(f"{split} row {index}: invalid fields or duplicate ID")
            try:
                payload = json.loads(row["payload"])
            except (TypeError, ValueError):
                raise ValueError(f"{split} row {index}: invalid JSON") from None
            if not isinstance(payload, list) or not all(
                isinstance(item, dict)
                and type(item.get("side")) is bool
                and isinstance(item.get("text"), str)
                for item in payload
            ):
                raise ValueError(f"{split} row {index}: invalid message schema")
            target = row.get("target")
            if split != "test" and (target is None or not target.strip()):
                raise ValueError(f"{split} row {index}: empty target")
            chats.append(Chat(chat_id, vertical, tuple(
                Message(item["side"], item["text"]) for item in payload
            ), target))
            seen.add(chat_id)
    if row_count != SIZES[split]:
        raise ValueError(f"{split}: expected {SIZES[split]} rows, got {row_count}")
    if split == "train" and not raw_train:
        chats = clean_train(chats)[0]
    if selected_ids is not None and {chat.chat_id for chat in chats} != selected_ids:
        raise ValueError(f"{split}: missing selected IDs")
    return chats


def clean_train(chats):
    seen = {}
    conflicts = set()
    exact_repeats = 0
    for chat in chats:
        previous = seen.setdefault(chat.chat_id, chat)
        if previous is chat:
            continue
        if previous == chat:
            exact_repeats += 1
        else:
            conflicts.add(chat.chat_id)
    clean = [chat for chat in seen.values() if chat.chat_id not in conflicts]
    return clean, {
        "duplicate_id_rows": len(chats) - len(seen),
        "identical_id_repeats": exact_repeats,
        "conflicting_ids": len(conflicts),
        "retained": len(clean),
    }


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_submission(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Invalid submission header")
        answers = {}
        for row in reader:
            if len(row) != 2 or not row[0] or not row[1].strip() or row[0] in answers:
                raise ValueError("Invalid submission row or duplicate ID")
            answers[row[0]] = row[1]
    return answers


def validate_submission(chats, answers):
    if {chat.chat_id for chat in chats} != answers.keys():
        raise ValueError("Submission IDs differ from input IDs")
    for chat in chats:
        answer = answers[chat.chat_id]
        if answer == NONE:
            continue
        if answer != answer.strip() or answer.endswith("?") or not any(
            not message.seller and answer in message.text for message in chat.messages
        ):
            raise ValueError(f"Invalid price citation for ID {chat.chat_id}")


def write_submission(path, chats, answers):
    validate_submission(chats, answers)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\r\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((chat.chat_id, answers[chat.chat_id]) for chat in chats)
    if read_submission(path) != answers:
        raise ValueError("Submission changed on CSV round trip")
