"""Признаки Candidate-stack и Both-guard."""
import math
from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.candidates import extract
from src.data import NONE, VERTICALS, validate_submission
from src.postprocessing import Evidence
from src.v3_context import candidate_context, sources

SEED = 42

PRESENCE_FEATURES = ("none_4b", "none_8b", "best_margin_4b", "best_margin_8b",
                     "price_gap_4b", "price_gap_8b", "shared_best_price", "candidates",
                     "greedy_agrees", "greedy_price_4b", "greedy_price_8b", "messages",
                     "log_chars", "blend_margin", *VERTICALS)
CANDIDATE_FEATURES = ("sum_4b", "sum_8b", "mean_4b", "mean_8b", "centered_4b", "centered_8b",
                      "length_4b", "length_8b", "retained_4b", "retained_8b", "is_none",
                      "greedy_4b", "greedy_8b", "regex", "non_price", *PRESENCE_FEATURES)


@dataclass
class Features:
    options: list
    counts: np.ndarray
    offsets: np.ndarray
    candidate: np.ndarray
    presence: np.ndarray
    margins: list
    greedy: np.ndarray


def build_features(chats, score_maps, greedy_maps):
    """Вычисляет признаки без доступа к эталонному ответу."""
    options, candidate, presence, margins, greedy = [], [], [], [], []
    for chat in chats:
        key = chat.chat_id
        a, b = [m[key] for m in greedy_maps]
        left, right = [{r["text"]: r for r in cache[key]["candidates"]} for cache in score_maps]
        if (left.keys() != right.keys() or NONE not in left
                or any(left[t]["sources"] != right[t]["sources"] for t in left)):
            raise ValueError(f"{key}: candidate union differs")
        # Порядок разрешает ничьи: сначала NONE, затем цены в лексикографическом порядке.
        texts = [NONE] + sorted(t for t in left if t != NONE and (left[t]["retained"] or right[t]["retained"]))
        pairs = [(left[t], right[t]) for t in texts]
        sums = np.array([[x["sum_logp"] for x in pair] for pair in pairs], dtype=float)
        lens = np.array([[x["tokens_with_eos"] for x in pair] for pair in pairs])
        retained = np.array([[x["retained"] for x in pair] for pair in pairs])
        if not (np.isfinite(sums).all() and (sums <= 1e-5).all() and (lens > 0).all() and retained[0].all()):
            raise ValueError(f"{key}: invalid candidate scores")
        means = sums / lens
        centered = means - means[0]
        ranks = [sorted(np.flatnonzero(retained[1:, j]) + 1, key=lambda i: (-centered[i, j], i))
                 for j in range(2)]
        best = [centered[ix[0], j] if len(ix) else 0. for j, ix in enumerate(ranks)]
        gaps = [centered[ix[0], j] - centered[ix[1], j] if len(ix) > 1 else 0.
                for j, ix in enumerate(ranks)]
        root = sums / np.sqrt(lens)
        blend = root.mean(axis=1)
        features = [*means[0], *best, *gaps, bool(ranks[0] and ranks[1] and ranks[0][0] == ranks[1][0]),
                    len(texts) - 1, a == b, a != NONE, b != NONE, len(chat.messages),
                    np.log1p(sum(len(m.text) for m in chat.messages)),
                    (blend[1:].max() - blend[0]) if len(texts) > 1 else 0.,
                    *(chat.vertical == v for v in VERTICALS)]
        for i, t in enumerate(texts):
            candidate.append([*sums[i], *means[i], *centered[i], *lens[i], *retained[i], t == NONE,
                              t == a, t == b, "extract" in left[t]["sources"],
                              left[t]["pp01_non_price"] or right[t]["pp01_non_price"], *features])
        options.append(texts)
        presence.append(features)
        margins.append({p: z - z[0] for p in (0, .5, 1) for z in (sums / lens**p,)})
        greedy.append(a)
    counts = np.asarray(list(map(len, options)), dtype=int)
    return Features(options, counts, np.r_[0, counts.cumsum()], np.asarray(candidate, dtype=float),
                    np.asarray(presence, dtype=float), margins, np.asarray(greedy, dtype=object))


def fit_candidate(params, matrix, labels, weights):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(**params, max_iter=500, random_state=SEED))
    return model.fit(matrix, labels, logisticregression__sample_weight=weights / weights.mean())


def predict_components(model, features):
    logits = model.decision_function(features.candidate)
    vectors = np.split(logits, features.counts.cumsum()[:-1])
    proposed = np.full(len(vectors), NONE, dtype=object)
    margins = np.zeros(len(vectors))
    for j, vector in enumerate(vectors):
        if len(vector) > 1:
            winner = 1 + np.argmax(vector[1:])
            proposed[j] = features.options[j][winner]
            margins[j] = vector[winner] - vector[0]
    return margins, proposed


def canonical_amount(text):
    if text == NONE:
        return None
    ready = next((x.amount for x in extract(text, 0) if x.start == 0 and x.end == len(text)), None)
    if ready is not None and math.isfinite(ready):
        return ready
    return None


def channel(row, vote, text, qa, price_max, gap):
    seen = row.get(text, {})
    margin = seen.get("margin")
    raw = (seen.get("start_logit"), seen.get("end_logit")) if qa else (seen.get("candidate_logit"), None)
    if text == NONE:
        raw = (row[NONE]["raw_logit"], None)
    return (np.nan if margin is None else margin, *(np.nan if x is None else x for x in raw),
            price_max, gap, row[NONE]["confidence"], seen.get("confidence", np.nan)
            if seen.get("confidence") is not None else np.nan, margin is not None, text == vote)


def linear(matrix, labels, weights=None):
    clf = make_pipeline(SimpleImputer(strategy="constant", fill_value=0., add_indicator=True, keep_empty_features=True),
                        StandardScaler(), LogisticRegression(C=.08, max_iter=500, random_state=SEED))
    kwargs = {"logisticregression__sample_weight": weights / weights.mean()} if weights is not None else {}
    return clf.fit(matrix, labels, **kwargs)


def guard_features(chats, qwen, greedy, roberta, roberta_votes):
    offsets = [0]
    matrix, choices = [], []
    for i, chat in enumerate(chats):
        key = chat.chat_id
        votes = [pred[key] for pred in (*greedy, *roberta_votes)]
        maps = [{row["text"]: row for row in model[key]["candidates"]} for model in roberta]
        maxima, gaps, priced = [], [], []
        for rows in maps:
            ordered = sorted((row["margin"] for text, row in rows.items()
                              if text != NONE and row["margin"] is not None), reverse=True)
            maxima.append(ordered[0] if ordered else np.nan)
            gaps.append(ordered[0] - ordered[1] if len(ordered) > 1 else np.nan)
            priced.append({text for text, row in rows.items() if row["margin"] is not None
                           and (len(text) <= 64 or text in votes)})
        q_index = {text: qwen.offsets[i] + j for j, text in enumerate(qwen.options[i])}
        q_set = set(q_index)
        texts = [NONE, *sorted(q_set.union(*priced) - {NONE})]
        evidence = Evidence(chat.messages)
        amount_spans, seller = sources(evidence)
        amounts = [canonical_amount(text) for text in votes]
        for text in texts:
            common = qwen.candidate[q_index[text]] if text in q_index else [
                *[np.nan] * (len(CANDIDATE_FEATURES) - len(PRESENCE_FEATURES)), *qwen.presence[i]]
            vector = candidate_context(evidence, text, amount_spans, seller).vector
            number = canonical_amount(text)
            same = [number is not None and number == value for value in amounts]
            details = [value for j, model in enumerate(maps)
                       for value in channel(model, votes[2 + j], text, j == 0, maxima[j], gaps[j])]
            supports = [text in options for options in priced]
            active = votes[2:]
            matrix.append([*common, *vector, *same, *details, *supports, active.count(text),
                           text in votes[:2], text not in q_set, text in active and text in votes[:2]])
        choices.append(texts)
        offsets.append(len(matrix))
    return choices, np.array(offsets), np.asarray(matrix, dtype=float)


def assemble(chats, qwen_scores, greedy, roberta_scores, roberta_votes, base_model, guard_model, config):
    for model in (*greedy, *roberta_votes):
        expected = {c.chat_id for c in chats}
        validate_submission(chats, {k: model[k] for k in expected})
    qwen = build_features(chats, qwen_scores, greedy)
    margins, proposed = predict_components(base_model, qwen)
    base = np.where(margins > config["base_cutoff"], proposed, NONE)
    texts, offsets, matrix = guard_features(chats, qwen, greedy, roberta_scores, roberta_votes)
    logits = guard_model.decision_function(matrix)
    answers = {}
    for i, chat in enumerate(chats):
        scores = logits[offsets[i]:offsets[i + 1]]
        old = texts[i].index(base[i])
        best = int(np.argmax(scores))
        chosen = best if scores[best] - scores[old] > config["both_guard_cutoff"] else old
        answers[chat.chat_id] = texts[i][chosen]
    validate_submission(chats, answers)
    return answers


def train_ensemble(chats, qwen_scores, greedy, roberta_scores, roberta_votes, config):
    qwen = build_features(chats, qwen_scores, greedy)
    y = [text == chat.target for chat, options in zip(chats, qwen.options, strict=True) for text in options]
    base = fit_candidate({"C": config["base_c"]}, qwen.candidate, y, np.repeat(1 / qwen.counts, qwen.counts))
    texts, offsets, matrix = guard_features(chats, qwen, greedy, roberta_scores, roberta_votes)
    counts = np.diff(offsets)
    labels = [text == chat.target for chat, options in zip(chats, texts, strict=True) for text in options]
    guard = linear(matrix, labels, np.repeat(1 / counts, counts))
    return base, guard
