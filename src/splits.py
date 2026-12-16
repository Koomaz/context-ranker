import re
from hashlib import blake2b

from sklearn.model_selection import StratifiedGroupKFold

from src.data import NONE, sha256

SEED = 42


def fingerprint(chat, *, canonical=False):
    if not canonical:
        return tuple((message.seller, message.text) for message in chat.messages)
    return tuple(
        (message.seller, " ".join(re.findall(r"\w+", message.text.casefold().replace("ё", "е"))))
        for message in chat.messages
    )


def group_chats(chats):
    parent = list(range(len(chats)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def connect(index, other):
        left, right = sorted((root(index), root(other)))
        parent[right] = left

    exact = {}
    token_edits = {}
    for index, chat in enumerate(chats):
        canonical = fingerprint(chat, canonical=True)
        if not any(text for _, text in canonical):
            continue
        connect(index, exact.setdefault(canonical, index))
        tokens = [token for role, message in canonical for token in (
            "[seller]" if role else "[buyer]", *message.split()
        )]
        # Совпадение после удаления токена учитывает одну небольшую правку.
        if not 13 <= len(tokens) <= 100:
            continue
        variants = [tokens]
        variants.extend(
            tokens[:offset] + tokens[offset + 1:]
            for offset, token in enumerate(tokens) if not token.startswith("[")
        )
        for variant in variants:
            key = blake2b(" ".join(variant).encode(), digest_size=16).digest()
            other = token_edits.setdefault(key, index)
            connect(index, other)
    return [root(index) for index in range(len(chats))]


def make_split(train, val, train_path, val_path):
    groups = group_chats([*train, *val])
    val_groups = set(groups[len(train):])
    retained = [
        (chat, group) for chat, group in zip(train, groups)
        if group not in val_groups
    ]
    excluded = [
        chat.chat_id for chat, group in zip(train, groups) if group in val_groups
    ]
    strata = [f"{chat.vertical}/{chat.target != NONE}" for chat, _ in retained]
    group_ids = [group for _, group in retained]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [
        [retained[index][0].chat_id for index in indices]
        for _, indices in splitter.split(group_ids, strata, group_ids)
    ]
    return {
        "seed": SEED,
        "train_sha256": sha256(train_path),
        "val_sha256": sha256(val_path),
        "holdout": folds[0],
        "inner_folds": folds[1:],
        "excluded_val_overlap": excluded,
        "group_count": len(set(group_ids)),
    }
