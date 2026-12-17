import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaiclab.terms import compile_terms, locate, point_terms, propose, run_terms
from mosaiclab.workflow import read_json, write_json


class Dictionary(unittest.TestCase):
    def test_position_and_threshold(self):
        chars = "甲乙丙丁"
        lookup = compile_terms(["乙丙", "乙丙", "甲", "甲戊", "丁甲"], chars)
        self.assertEqual(lookup, {"乙丙": (1, 2), "丁甲": (3, 0)})
        matrix = np.array([[1, 1, 1, 1], [40, 3, 30, 50], [40, 40, 4, 50]])
        matches, trials = locate(matrix, lookup, limit=4, scale=4.0)
        self.assertEqual(trials, 4)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["term"], "乙丙")
        self.assertEqual(matches[0]["position"], 2)
        self.assertEqual(propose("甲甲甲", matches, trials), "甲乙丙")
        self.assertEqual(propose("", matches, trials), "")
        self.assertEqual(propose("甲甲甲", matches, 100), "甲甲甲")
        self.assertFalse(locate(matrix, lookup, limit=3.999, scale=4.0)[0])

    def test_uniform_and_missing_glyphs(self):
        chars = "甲乙丙丁"
        words = compile_terms(["乙丙", "丙乙", "甲丙"], chars)
        grid = np.zeros((3, 4))
        grid[2] = np.inf
        matches, trials = locate(grid, words, limit=0, scale=1)
        self.assertEqual(len(matches), 3)
        self.assertEqual(propose("甲甲甲", matches, trials), "甲甲甲")
        with self.assertRaises(ValueError):
            locate(grid, words, limit=0, scale=0)

    def test_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root / "evidence.json", dict(lines=[dict(id="a", count=2)], charset="xyz"))
            np.savez(root / "errors.npz", **{"0": np.array([[1, 60, 60], [70, 0, 60]])})
            write_json(
                root / "results.json",
                dict(lines=[dict(id="a", scale=2, limit=3, top=[dict(text="zz")])]),
            )
            (root / "list.txt").write_text("xy\n", encoding="utf-8")
            run_terms(root, root / "list.txt", root / "out")
            self.assertEqual(read_json(root / "out/prediction.json"), {"a": "xy"})
            self.assertEqual(read_json(root / "out/terms.json")["lines"][0]["original"], "zz")

    def test_point_terms_require_three_hanzi_and_consistent_positions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            table = dict(
                charset="甲乙丙丁戊己", lines=[dict(id="1", text="丁戊己", array="line_1")]
            )
            write_json(root / "substitutions.json", table)
            costs = np.full((3, 6), 30.0)
            np.fill_diagonal(costs, 0.0)
            np.savez(root / "deltas.npz", line_1=costs)
            pred, words = root / "initial.json", root / "list.txt"
            write_json(pred, {"1": "丁戊己"})
            words.write_text("甲乙丙\n甲乙\n", encoding="utf-8")
            self.assertEqual(point_terms(root, pred, words, root / "triple"), {"1": "甲乙丙"})
            words.write_text("甲乙\n", encoding="utf-8")
            self.assertEqual(point_terms(root, pred, words, root / "pair"), {"1": "丁戊己"})
            write_json(pred, {"1": "丁戊"})
            with self.assertRaisesRegex(ValueError, "等长"):
                point_terms(root, pred, words, root / "bad")
            self.assertFalse((root / "bad").exists())
