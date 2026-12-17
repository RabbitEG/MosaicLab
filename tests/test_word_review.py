import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaiclab.clues import make_clues
from mosaiclab.workflow import read_json, write_json

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import word_review as wr


class WordReview(unittest.TestCase):
    def setUp(self):
        self.chars = "甲乙丙丁"
        self.a = np.zeros((3, 4))
        self.span = dict(position=1, length=3, count=1, truncated=False, words=["乙乙乙"])
        self.line = dict(spans=[self.span])

    def options(self, models=("乙乙乙",)):
        return list(wr.candidates("甲甲甲", self.line, self.chars, self.a, 1, models))

    def test_single_displayed_item_is_not_unique(self):
        self.span.update(count=12, truncated=True)
        self.assertEqual(self.options()[0]["reason"], "insufficient_visual_support")
        self.span.pop("count")
        with self.assertRaises(ValueError):
            self.options()

    def test_verified_costs_and_support(self):
        self.assertEqual(self.options(("乙乙甲", "甲乙乙", None)), [])
        self.a[0, 1] = 1
        self.assertEqual(self.options()[0]["reason"], "pending")
        for invalid in (1.1, np.inf):
            self.a[0, 1] = invalid
            self.assertEqual(self.options()[0]["reason"], "outside_evidence")
        self.span.update(words=["乙丁外"])
        self.assertEqual(self.options(["乙丁外"])[0]["reason"], "unknown_character")

    def test_two_characters_require_strict_improvement(self):
        self.span.update(length=2, words=["乙乙"])
        self.assertEqual(self.options()[0]["reason"], "insufficient_visual_support")
        self.a[1, 0] = 1
        self.assertEqual(self.options()[0]["reason"], "pending")

    def test_model_check_and_overlaps(self):
        for values in (None, [1, 0, 0], [-7, 2, 6]):
            self.assertEqual(wr.apply_words("甲甲甲", self.options(), lambda *a: values), "甲甲甲")
        with self.assertRaises(ValueError):
            wr.apply_words("甲甲甲", self.options(), lambda *a: [0, 1, np.nan])
        candidates = self.options()
        self.assertEqual(wr.apply_words("甲甲甲", candidates, lambda *a: [1, 2, 4]), "乙乙乙")
        self.assertEqual(candidates[0]["reason"], "accepted")
        options = self.options()
        options.append(options[0] | dict(position=2, original="甲甲", word="丁乙"))
        self.assertEqual(wr.apply_words("甲甲甲", options, lambda *a: [1, 2, 4]), "甲甲甲")
        self.assertEqual([item["reason"] for item in options], ["conflict", "conflict"])

    def test_neighborhood_needs_to_improve_as_well(self):
        self.span["words"] = ["甲乙甲"]
        options = self.options(["甲乙甲"])
        self.assertEqual(wr.apply_words("甲甲甲", options, lambda *a: [-5, 4, -2]), "甲甲甲")
        self.assertEqual(options[0]["reason"], "context_rejected")

    def test_cli_keeps_original_evidence_immutable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            line = dict(id="x", slots=[{}] * 3, text="甲甲甲", array="t")
            write_json(root / "substitutions.json", dict(lines=[line], limit=1, charset=self.chars))
            np.savez(root / "deltas.npz", t=self.a)
            (root / "dict").write_text("乙乙乙\n", encoding="utf-8")
            (root / "vocab.txt").write_text(
                "[MASK]\n[CLS]\n[SEP]\n[UNK]\n甲\n乙\n", encoding="utf-8"
            )
            make_clues(root, root / "clues", dictionaries=[root / "dict"])
            write_json(root / "base", dict(x="甲甲甲"))
            write_json(root / "proposal", dict(x="乙乙乙"))
            args = [
                str(root),
                str(root / "clues/clues.json"),
                str(root / "base"),
                str(root / "proposal"),
                "--out",
                str(root / "new"),
                "--model",
                str(root),
            ]

            def fake_scores(model, vocab, text, **kwargs):
                a = np.zeros((len(text), len(vocab)))
                a[:, vocab["乙"]] = 3
                return a

            with (
                patch.object(wr, "load_model", return_value=None),
                patch.object(wr, "masked_scores", side_effect=fake_scores),
            ):
                wr.main(args)
            self.assertEqual(read_json(root / "base")["x"], "甲甲甲")
            self.assertEqual(read_json(root / "new/prediction.json")["x"], "乙乙乙")
            self.assertEqual(
                read_json(root / "new/audit.json")["lines"][0]["items"][0]["reason"], "accepted"
            )
            np.savez(root / "deltas.npz", t=self.a + 1)
            with self.assertRaisesRegex(ValueError, "哈希"):
                wr.main(args)
