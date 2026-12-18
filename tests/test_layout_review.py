import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from mosaiclab.layout_review import rank, run, variants
from mosaiclab.workflow import digest


class VariantTests(unittest.TestCase):
    def test_whole_path_forced_moved_ascii_and_cost_gate(self):
        chars = "甲A乙丙B丁"
        index = {c: i for i, c in enumerate(chars)}
        paths = [
            {"text": "甲A乙", "x": [0, 5, 10], "cost": 1},
            {"text": "丙B丁", "x": [0, 6, 10], "cost": 6},
            {"text": "丙B丁", "x": [0, 6, 10], "cost": 6.1},
        ]
        matrix = np.zeros((3, 3, len(chars)))
        matrix[1, 0, index["甲"]] = 21.1
        actual = list(variants("甲A乙", paths, matrix, index, limit=21, max_cost=5))
        self.assertEqual(actual, [(0, "甲A乙"), (1, "丙A乙"), (1, "丙B乙")])
        matrix[1, 1, index["B"]] = 21.1
        self.assertEqual(
            list(variants("甲A乙", paths, matrix, index, limit=21, max_cost=5)),
            [(0, "甲A乙"), (1, "丙A乙")],
        )

    def test_protected_dates_unknown_characters_and_pathless(self):
        chars = "1月甲2乙"
        index = {c: i for i, c in enumerate(chars)}
        paths = [
            {"text": "1月甲", "x": [0, 5, 10], "cost": 0},
            {"text": "2月乙", "x": [1, 5, 11], "cost": 1},
        ]
        matrix = np.zeros((2, 3, len(chars)))
        matrix[1, 0, index["1"]] = np.inf
        self.assertEqual(
            list(variants("1月甲", paths, matrix, index, limit=21, max_cost=5)), [(0, "1月甲")]
        )
        self.assertEqual(list(variants("X月甲", paths, matrix, index, limit=21, max_cost=5)), [])
        self.assertEqual(list(variants("1月甲", [], matrix, index, limit=21, max_cost=5)), [])


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"path": 1, "text": "甲", "visual": 10.0, "width": 2.0, "cost_delta": 0.0},
            {"path": 2, "text": "乙", "visual": 12.0, "width": 3.0, "cost_delta": 1.0},
            {"path": 3, "text": "丙", "visual": 8.0, "width": 1.0, "cost_delta": 2.0},
        ]

    def test_ranking_penalizes_regressions_and_applies_inclusive_margin(self):
        winner, rows = rank(self.records, [10.0, 18.0, 15.0], 4.0)
        self.assertEqual([row["gain"] for row in rows], [0, 4, 3])
        self.assertEqual(winner["path"], 2)
        self.assertEqual(rows[1]["language_delta"], 8)
        self.assertEqual(rank(self.records, [10.0, 18.0, 15.0], 4.1)[0]["path"], 1)
        self.assertNotIn("gain", self.records[0])

    def test_invalid_scores_margin_or_reference(self):
        for records, scores, margin in [
            ([], [], 1),
            (self.records[1:], [1, 2], 1),
            (self.records, [1], 1),
            (self.records, [1, float("nan"), 1], 1),
            (self.records, [1, 2, 3], -1),
            (self.records, [1, 2, 3], float("inf")),
        ]:
            with self.subTest(scores=scores, margin=margin), self.assertRaises(ValueError):
                rank(records, scores, margin)


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "layouts"
        self.folder.mkdir()
        for name in ("layouts.json", "scores.npz"):
            (self.folder / name).write_text(name)
        self.prediction = self.root / "prediction.json"
        self.prediction.write_text(json.dumps({"a": "甲A乙", "b": "甲A乙", "c": "甲A乙"}))
        self.out = self.root / "out"
        self.paths = [
            {"text": "甲A乙", "x": [0, 5, 10], "cost": 0},
            {"text": "丙B乙", "x": [0, 6, 10], "cost": 1},
        ]
        chars = "甲A乙丙B"
        matrix = np.zeros((2, 3, len(chars)))
        matrix[1, 0, chars.index("甲")] = 22
        meta = {
            "charset": chars,
            "inputs": {"job": {"path": "fake-job"}, "joint": {"path": "fake-joint"}},
            "lines": [
                {"id": "a", "candidates": self.paths},
                {"id": "b", "candidates": self.paths[:1]},
                {"id": "c", "candidates": self.paths},
            ],
            "tolerance": 0.5,
        }
        joint = {"lines": [{"id": key} for key in ("a", "b", "c")]}
        pred = {key: "甲A乙" for key in ("a", "b", "c")}
        self.load = patch(
            "mosaiclab.layout_review.load", return_value=(meta, [matrix, matrix[:1], matrix])
        )
        self.load_job = patch(
            "mosaiclab.layout_review.load_job", return_value=(joint, pred, None, None)
        )
        self.load.start()
        self.load_job.start()
        self.addCleanup(self.load.stop)
        self.addCleanup(self.load_job.stop)

    def render(self, image, font, joint, row, plans):
        return [
            {
                "path": h + 1,
                "text": text,
                "drift": 1 if row["id"] == "c" and h else 0,
                "cost_delta": h,
                "visual": h,
                "width": 0,
            }
            for h, text in plans
        ]

    def test_run_scores_only_eligible_variants_and_records_provenance(self):
        scorer = Mock(return_value=([[0, 8, 7]], {"name": "fake"}))
        with patch("mosaiclab.layout_review.render", side_effect=self.render):
            result = run(self.folder, self.prediction, self.out, scorer, context_chars=5)
        scorer.assert_called_once_with([(["甲A乙\n", "丙A乙\n", "丙B乙\n"], "")])
        self.assertEqual(result, {"a": "丙A乙", "b": "甲A乙", "c": "甲A乙"})
        audit = json.loads((self.out / "review.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["model"], {"name": "fake"})
        self.assertEqual(audit["lines"][0]["path"], 2)
        self.assertEqual(audit["lines"][1]["context"], "甲A乙\n")
        self.assertEqual(audit["lines"][2]["context"], "\n甲A乙\n")
        self.assertEqual(audit["lines"][2]["candidates"][0]["path"], 1)
        self.assertEqual(audit["inputs"]["layouts"], digest(self.folder / "layouts.json"))
        self.assertEqual(audit["inputs"]["scores"], digest(self.folder / "scores.npz"))
        self.assertEqual(audit["inputs"]["prediction"], digest(self.prediction))
        self.assertEqual(audit["prediction_sha256"], digest(self.out / "prediction.json"))

    def test_rejects_bad_batches_and_nonempty_output(self):
        with patch("mosaiclab.layout_review.render", side_effect=self.render):
            with self.assertRaises(ValueError):
                run(self.folder, self.prediction, self.out, lambda requests: ([], None))
            self.assertFalse(self.out.exists())
            self.out.mkdir()
            marker = self.out / "marker"
            marker.write_text("keep")
            with self.assertRaises(ValueError):
                run(self.folder, self.prediction, self.out, lambda requests: ([[0, 8, 7]], None))
            self.assertEqual(marker.read_text(), "keep")

    def test_no_viable_variants_skips_scorer(self):
        scorer = Mock(side_effect=AssertionError("must not call scorer"))
        with patch("mosaiclab.layout_review.render", return_value=[]):
            result = run(self.folder, self.prediction, self.out, scorer)
        self.assertEqual(result, {"a": "甲A乙", "b": "甲A乙", "c": "甲A乙"})
        scorer.assert_not_called()
        audit = json.loads((self.out / "review.json").read_text(encoding="utf-8"))
        self.assertIsNone(audit["model"])

    def test_invalid_options_fail_before_writing(self):
        for options in (
            {"limit": -1},
            {"max_cost": float("inf")},
            {"context_chars": -1},
            {"context_chars": True},
            {"margin": float("nan")},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                run(self.folder, self.prediction, self.out, Mock(), **options)
            self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
