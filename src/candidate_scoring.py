import math
import re
from types import SimpleNamespace

from src.candidates import chat_candidates
from src.data import NONE
from src.postprocessing import Evidence
from src.sft import encode_prompt

PROMPT_LIMIT = 1536 - 40
MAIN_SOURCES = {"extract", "r32"}


def build_candidates(messages, r32, r16, pp08):
    evidence = Evidence(messages)
    sources = {NONE: {"none"}}
    for candidate in chat_candidates(SimpleNamespace(messages=messages)):
        text = candidate.text
        if text == text.strip() and not text.endswith("?"):
            sources.setdefault(text, set()).add("extract")
    for source, value in (("r32", r32), ("r16", r16), ("pp08", pp08)):
        if value != NONE and evidence.occurrences(value):
            sources.setdefault(value, set()).add(source)
    return [
        {"text": value, "sources": sorted(origin), "main": value == NONE or bool(origin & MAIN_SOURCES)}
        for value, origin in sorted(sources.items())
    ]


def prepare_prompt(tokenizer, vertical, messages, candidates, *, prompt_limit=PROMPT_LIMIT):
    tokens, retained, full = encode_prompt(
        tokenizer, SimpleNamespace(vertical=vertical, messages=messages), prompt_limit
    )
    evidence = Evidence(retained)
    rows = []
    for candidate in candidates:
        value = candidate["text"]
        spots = evidence.occurrences(value)
        ids = tokenizer.encode(value, add_special_tokens=False)
        # EOS добавляется один раз, как при дообучении.
        if not ids or tokenizer.eos_token_id in ids:
            raise ValueError(f"Unexpected EOS or empty continuation in {value!r}")
        ids.append(tokenizer.eos_token_id)
        rows.append({
            **candidate, "retained": value == NONE or bool(spots),
            "pp01_non_price": bool(spots) and all(evidence.non_price(spot) for spot in spots),
            "tokens_with_eos": len(ids), "token_ids": ids, "sum_logp": None,
        })
    return tokens, full, rows


def ranking(rows, power, *, extended, threshold=0.0):
    available = [row for row in rows if row["retained"] and (extended or row["main"])]
    none = next(row for row in available if row["text"] == NONE)
    prices = [row for row in available if row["text"] != NONE]
    if not prices:
        return NONE, None, None, None

    def score(row):
        return row["sum_logp"] / row["tokens_with_eos"] ** power

    best_price = min(prices, key=lambda row: (-score(row), row["text"]))
    margin = score(best_price) - score(none)
    values = sorted(map(score, available), reverse=True)
    return (best_price["text"] if margin > threshold else NONE,
            best_price["text"], margin, values[0] - values[1])


def score_batch(model, prompt, responses, device, *, prefix_cache=None):
    import torch
    from transformers import DynamicCache

    start = len(prompt) - 1
    count = len(responses)
    width = max(map(len, responses))
    if prefix_cache is None:
        inputs = [prompt + response[:-1] + [0] * (width - len(response)) for response in responses]
        kwargs = {"use_cache": False,
                  "logits_to_keep": torch.arange(start, start + width, device=device)}
    else:
        inputs = [[prompt[-1], *response[:-1], *([0] * (width - len(response)))]
                  for response in responses]
        # Обновления DynamicCache не должны затрагивать общий префикс.
        cache = DynamicCache(
            ddp_cache_data=((key.expand(count, -1, -1, -1), val.expand(count, -1, -1, -1))
                            for key, val in prefix_cache),
            config=model.config,
        )
        kwargs = {"past_key_values": cache, "use_cache": True, "logits_to_keep": width}
    output = model(input_ids=torch.tensor(inputs, dtype=torch.long, device=device), **kwargs)
    logits = output.logits.float()
    targets = torch.tensor([response + [0] * (width - len(response)) for response in responses],
                           dtype=torch.long, device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(
        [len(response) for response in responses], device=device
    )[:, None]
    token_scores = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(dim=-1)
    sums = token_scores.masked_fill(~mask, 0).sum(dim=-1).tolist()
    if not all(math.isfinite(value) and value <= 1e-5 for value in sums):
        raise ValueError("Invalid log probability")
    return sums


def make_prefix_cache(model, prompt, device):
    import torch

    prefix = torch.tensor([prompt[:-1]], dtype=torch.long, device=device)
    return model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values.to_legacy_cache()


def score_reference(model, prompt, response, device):
    import torch

    # Каждый токен ответа, включая EOS, оценивается на предыдущей позиции.
    inputs = torch.tensor([prompt + response], dtype=torch.long, device=device)
    full = model(input_ids=inputs, use_cache=False).logits[0]
    shifted = full[len(prompt) - 1:-1].float()
    loss = torch.nn.functional.cross_entropy(shifted, inputs[0, -len(response):], reduction="sum")
    return -loss.item()
