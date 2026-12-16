from collections import Counter

from src.data import NONE, VERTICALS


def evaluate(chats, predictions):
    if {chat.chat_id for chat in chats} != predictions.keys():
        raise ValueError("Predictions must cover the evaluation IDs exactly")
    counts = {vertical: Counter() for vertical in VERTICALS}
    for chat in chats:
        target = chat.target
        prediction = predictions[chat.chat_id]
        if target is None or not isinstance(prediction, str) or not prediction.strip():
            raise ValueError("Evaluation requires labels and nonempty string predictions")
        counter = counts[chat.vertical]
        counter["rows"] += 1
        counter["predicted"] += prediction != NONE
        counter["target"] += target != NONE
        if prediction == target:
            counter["correct"] += target != NONE
            counter["exact"] += 1
        elif target == NONE:
            counter["extra_price"] += 1
        elif prediction == NONE:
            counter["missed_price"] += 1
        else:
            counter["wrong_price"] += 1
        if prediction != NONE:
            containing = [message for message in chat.messages if prediction in message.text]
            counter["not_substring"] += not containing
            counter["seller_only"] += bool(containing) and all(msg.seller for msg in containing)

    def rates(counter):
        hits = counter["correct"]
        predicted, target = counter["predicted"], counter["target"]
        return {
            **{name: counter[name] for name in (
                "rows", "predicted", "target", "correct", "extra_price",
                "missed_price", "wrong_price", "not_substring", "seller_only",
            )},
            "f1": 2 * hits / (predicted + target) if predicted + target else 0.0,
            "precision": hits / predicted if predicted else 0.0,
            "recall": hits / target if target else 0.0,
            "exact_match": counter["exact"] / counter["rows"] if counter["rows"] else 0.0,
        }

    by_vertical = {vertical: rates(counter) for vertical, counter in counts.items()}
    return {
        "macro_f1": sum(row["f1"] for row in by_vertical.values()) / len(VERTICALS),
        "by_vertical": by_vertical,
        "micro": rates(sum(counts.values(), Counter())),
    }
