import csv
import tempfile
import unittest
from pathlib import Path

from src.candidates import chat_candidates
from src.data import NONE, Chat, Message, read_submission, validate_submission, write_submission
from src.io import ROOT, read_json
from src.metrics import evaluate
from src.sft import guarded_answer


class ReleaseTests(unittest.TestCase):
    def test_exact_quote_and_buyer_role(self):
        chat = Chat("007", "Goods", (Message(True, "Цена 9 000 руб."), Message(False, "Дам 1 200 руб?")))
        options = {c.text for c in chat_candidates(chat)}
        self.assertIn("1 200", options)
        self.assertNotIn("9 000", options)
        self.assertEqual(guarded_answer(chat, "1 200 руб?"), "1 200 руб")
        self.assertEqual(guarded_answer(chat, "9 000"), NONE)
        with self.assertRaises(ValueError):
            validate_submission([chat], {"007": "9 000"})

    def test_metric_ignores_true_none_and_requires_exact_text(self):
        chats = [
            Chat("a", "Goods", (Message(False, "Дам 1 200"),), "1 200"),
            Chat("b", "Goods", (Message(False, "Дам 1500 руб"),), "1500 руб"),
            Chat("c", "Goods", (Message(False, "Когда можно посмотреть?"),), NONE),
            *[Chat(v, v, (Message(False, "Дам 2000"),), "2000")
              for v in ("Transport", "Realty", "Services")],
        ]
        predictions = {"a": "1 200", "b": "1500", "c": NONE,
                       "Transport": "2000", "Realty": "2000", "Services": "2000"}
        metrics = evaluate(chats, predictions)
        self.assertEqual(metrics["by_vertical"]["Goods"]["f1"], .5)
        self.assertEqual(metrics["macro_f1"], .875)

    def test_csv_order_header_and_leading_zero(self):
        chats = [Chat("007", "Goods", (Message(False, "12,5к устроит"),)),
                 Chat("008", "Goods", (Message(False, "Добрый день"),))]
        expected = {"007": "12,5к", "008": "NONE"}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "answer.csv"
            write_submission(path, chats, expected)
            self.assertEqual(list(read_submission(path).items()), list(expected.items()))
            with path.open(newline="", encoding="utf-8") as file:
                self.assertEqual(next(csv.reader(file)), ["chat_id", "target_price"])
            self.assertIn(b"\r\n", path.read_bytes())

    def test_frozen_configuration_and_groups(self):
        config = read_json(ROOT / "configs/final.json")
        self.assertEqual(config["both_guard_cutoff"], 1.15)
        split = read_json(ROOT / "configs/splits.json")
        self.assertEqual({key: len(rows) for key, rows in split["parts"].items()},
                         {"train": 10699, "checkpoint": 1197, "dev": 2777, "closed": 1190, "holdout": 3967})
        group = {name: {split["groups"][str(i)] for i in ids} for name, ids in split["parts"].items()}
        group.update({name: set(g) for name, g in split["external_groups"].items()})
        for held in ("train", "checkpoint"):
            self.assertTrue(all(not group[held] & value for name, value in group.items() if name != held))
        oof = read_json(ROOT / "configs/oof.json")["folds"]
        rows = [pos for fold in oof for pos in fold["valid"]]
        self.assertEqual(sorted(rows), list(range(2777)))


if __name__ == "__main__":
    unittest.main()
