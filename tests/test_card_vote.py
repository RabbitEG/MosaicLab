import tempfile
import unittest
from pathlib import Path

from mosaiclab.card_vote import combine, review
from mosaiclab.workflow import digest, read_json, write_json


def make_card(*options):
    return dict(
        base="甲乙",
        paths=[
            dict(path=i, slots=[[s, [0] * len(s)] for s in path])
            for i, path in enumerate(options, 1)
        ],
    )


class Votes(unittest.TestCase):
    def test_common_path_and_competing_layouts(self):
        card = make_card(["甲丙", "乙"], ["甲", "乙丁"])
        res = combine(card, ["丙丁", "丙丁", "甲乙"])
        self.assertEqual(res["reason"], "competing_layouts")
        self.assertEqual(res["selected"], "甲乙")
        self.assertEqual(res["reply_paths"], [[], [], [1, 2]])
        res = combine(card, ["丙丁", "丙丁", "丙乙"])
        self.assertEqual(res["reason"], "accepted")
        self.assertEqual(res["selected"], "丙乙")
        self.assertEqual(res["reply_paths"], [[], [], [1]])

    def test_majority_and_incompatible_unchanged_glyph(self):
        card = make_card(["丙", "丁"])
        self.assertEqual(combine(card, ["丙乙"])["reason"], "no_compatible_path")
        self.assertEqual(combine(card, ["丙丁", "甲乙"])["reason"], "no_majority_changes")
        self.assertEqual(combine(card, ["丙丁", "甲乙", "丙丁"])["selected"], "丙丁")
        for invalid in ([], ["甲"], ["甲乙丙"], [23]):
            with self.assertRaises(ValueError):
                combine(card, invalid)

    def test_cli_data_and_tamper(self):
        with tempfile.TemporaryDirectory() as s:
            p = Path(s)
            out = p / "out"
            a = p / "a.json"
            write_json(p / "cards.json", {"a": make_card(["甲丙", "乙"])})
            write_json(p / "prediction.json", {"a": "甲乙"})
            write_json(
                p / "audit.json",
                dict(outputs={n: digest(p / n) for n in ["cards.json", "prediction.json"]}),
            )
            for raw in ['{"a":"丙乙","a":"甲乙"}', "{}", "[]", '{"a":"甲"}']:
                a.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    review(p, [a], out)
            write_json(a, {"a": "丙乙"})
            with self.assertRaises(ValueError):
                review(p, [a, a], out)
            self.assertEqual(review(p, [a], out), {"a": "丙乙"})
            self.assertEqual(read_json(out / "votes.json")["lines"]["a"]["reply_paths"], [[1]])
            self.assertEqual(read_json(out / "prediction.json"), {"a": "丙乙"})
            with self.assertRaises(ValueError):
                review(p, [a], out)
            write_json(p / "cards.json", {})
            with self.assertRaisesRegex(ValueError, "differs"):
                review(p, [a], p / "new")

    def test_hidden_card_refusal(self):
        with tempfile.TemporaryDirectory() as s:
            p = Path(s)
            write_json(p / "audit.json", dict(hide_text=True))
            with self.assertRaisesRegex(ValueError, "unmasked"):
                review(p, [p / "vote.json"], p / "new")
