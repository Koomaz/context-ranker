import math

import torch

from src.data import NONE
from v3_02_data import quote_spans, row_chat


def rank_coordinates(window, text, a, b):
    i, left, _ = window["offsets"][a]
    j, _, right = window["offsets"][b]
    if i != j:
        raise ValueError("A rank candidate spans separate messages")
    line = window["row"]["messages"][i][1]
    start = line.find(text, left, right)
    if start < 0:
        start = next((first for message, first, last in quote_spans(row_chat(window["row"]), text)
                      if message == i and first < right and last > left), -1)
    if start < 0:
        raise ValueError("The exact rank candidate is absent from its buyer offsets")
    return {"message": i, "start": start, "end": start + len(text)}


def windows(row, tokenizer, length, task, *, training=False):
    chat = row_chat(row)
    tokens = tokenizer(f"Категория: {chat.vertical}\n", add_special_tokens=False)["input_ids"]
    offsets = [None] * len(tokens)
    index = {}
    for i, message in enumerate(chat.messages):
        prefix = tokenizer("Продавец: " if message.seller else "Покупатель: ", add_special_tokens=False)["input_ids"]
        enc = tokenizer(message.text, add_special_tokens=False, return_offsets_mapping=True)
        tokens.extend(prefix)
        offsets.extend([None] * len(prefix))
        for token, (left, right) in zip(enc["input_ids"], enc["offset_mapping"], strict=True):
            position = len(tokens)
            tokens.append(token)
            if not message.seller and left < right:
                a = (i, left, "left")
                b = (i, right, "right")
                index.setdefault(a, position)
                index[b] = position
                offsets.append((i, left, right))
            else:
                offsets.append(None)
        tokens.append(tokenizer.sep_token_id)
        offsets.append(None)
    candidates = row["candidates"]
    names = set(candidates) if task == "rank" else ({chat.target} if training else set())
    spans = {}
    for value in (x for x in names if x not in (None, NONE)):
        spans[value] = []
        for i, start, end in quote_spans(chat, value):
            first = index.get((i, start, "left"))
            last = index.get((i, end, "right"))
            if first is not None and last is not None and first <= last and (task == "rank" or last - first <= 32):
                spans[value].append((first, last))
    # Candidate head can also score a quote whose endpoints fall within a BPE token.
    # Output still refers to the original literal candidate, not decoded BPE text.
    if task == "rank":
        for value in (x for x in candidates if x != NONE and not spans.get(x)):
            for i, a, b in quote_spans(chat, value):
                overlap = [j for j, off in enumerate(offsets) if off and off[0] == i and off[1] < b and off[2] > a]
                if overlap:
                    spans[value].append((overlap[0], overlap[-1]))
    width = length - 2
    result = []
    for first in range(0, len(tokens), width - 72):
        last = min(len(tokens), first + width)
        local = [(value, a - first + 1, b - first + 1) for value, items in spans.items() for a, b in items
                 if first <= a <= b < last]
        result.append({"ids": [tokenizer.cls_token_id, *tokens[first:last], tokenizer.sep_token_id],
                       "offsets": [None, *offsets[first:last], None], "spans": local,
                       "row": row, "window": len(result)})
        if last == len(tokens):
            break
    return result


def prepare(rows, tok, length, task, training=False):
    found = []
    skipped = 0
    for row in rows:
        wins = windows(row, tok, length, task, training=training)
        if training and row["target"] != NONE and not any(
                name == row["target"] for win in wins for name, _, _ in win["spans"]):
            skipped += 1
            continue
        found.extend(wins)
    return found, skipped


def batch_tensors(windows, pad):
    width = (max(len(win["ids"]) for win in windows) + 7) // 8 * 8
    ids = torch.full((len(windows), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, w in enumerate(windows):
        ids[i, :len(w["ids"])] = torch.tensor(w["ids"], dtype=torch.long)
        mask[i, :len(w["ids"])] = 1
    return ids.cuda(), mask.cuda()


def confidence(margin):
    return 1 / (1 + math.exp(-max(-60., min(60., margin))))


def options(task, window, values):
    if task == "rank":
        none = float(values[0])
        return none, [
            (text, float(logit) - none, dict({"candidate_logit": float(logit), "none_logit": none},
                                           **rank_coordinates(window, text, a, b)))
            for (text, a, b), logit in zip(window["spans"], values[1:], strict=True)
        ]
    none = float(values[0, 0] + values[0, 1])
    legal = [i for i, off in enumerate(window["offsets"]) if off]
    starts = sorted(legal, key=lambda i: -float(values[i, 0]))[:12]
    ends = sorted(legal, key=lambda i: -float(values[i, 1]))[:12]
    picks = []
    for a in starts:
        i, left, _ = window["offsets"][a]
        for b in ends:
            j, _, right = window["offsets"][b]
            if a > b or b - a > 32 or i != j:
                continue
            line = window["row"]["messages"][i][1]
            text = line[left:right]
            stripped = text.strip().removesuffix("?").rstrip()
            if not stripped or stripped == NONE or not any(c.isdigit() or c.isalpha() for c in stripped):
                continue
            start = left + len(text) - len(text.lstrip())
            score = float(values[a, 0] + values[b, 1])
            picks.append((stripped, score - none, {"start_logit": float(values[a, 0]),
                        "end_logit": float(values[b, 1]), "none_logit": none, "message": i,
                        "start": start, "end": start + len(stripped)}))
    return none, picks


@torch.inference_mode()
def infer(model, task, prepared, rows, pad, batch, tag):
    model.eval()
    result = {row["id"]: {"scores": {}, "none": None} for row in rows}
    for start in range(0, len(prepared), batch):
        windows = prepared[start:start + batch]
        ids, mask = batch_tensors(windows, pad)
        with torch.autocast("cuda", dtype=torch.float16):
            output = model(ids, mask, windows)
        for window, gpu_values in zip(windows, output, strict=True):
            values = gpu_values.cpu()
            if not torch.isfinite(values).all():
                raise FloatingPointError(f"{tag}: non-finite logits")
            none, candidates = options(task, window, values)
            entry = result[window["row"]["id"]]
            if entry["none"] is None or none > entry["none"]["raw_logit"]:
                entry["none"] = {"raw_logit": none, "window": window["window"]}
            for text, margin, info in candidates:
                old = entry["scores"].get(text)
                if old is None or margin > old["margin"]:
                    entry["scores"][text] = {"text": text, "margin": margin, "confidence": confidence(margin),
                                             "window": window["window"], **info}
        if (start // batch + 1) % 500 == 0:
            print(f"{tag} windows {min(start + batch, len(prepared))}/{len(prepared)}", flush=True)
    predictions, details = {}, []
    for row in rows:
        key = row["id"]
        entry = result[key]
        ordered = sorted(entry["scores"].values(), key=lambda x: (-x["margin"], x["text"]))
        best = ordered[0] if ordered else None
        predictions[key] = best["text"] if best is not None and best["margin"] > 0 else NONE
        none = {"text": NONE, "margin": 0.0, "confidence": confidence(-best["margin"]) if best else 1.,
                **entry["none"]}
        if task == "rank":
            # Null means the span could not be represented in any window.
            ordered.extend({"text": text, "margin": None, "confidence": None}
                           for text in row["candidates"] if text != NONE and text not in entry["scores"])
        details.append({"chat_id": key, "vertical": row["vertical"], "prediction": predictions[key],
                        "candidates": [none, *(ordered if task == "rank" else ordered[:10])]})
    return predictions, details
