import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaiclab.clues import main, make_clues
from mosaiclab.workflow import digest, read_json, write_json


class JointClues(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.pred = self.run / "guess"
        self.out = self.run / "out"
        self.table = self.run / "substitutions.json"
        self.info = dict(
            charset="甲乙A",
            limit=1,
            lines=[
                dict(id="1", array="a", text="甲甲", slots=[{}, {}]),
                dict(id="2", text="", slots=[]),
            ],
        )
        write_json(self.table, self.info)
        write_json(self.pred, {"1": "乙乙", "2": ""})
        np.savez(self.run / "deltas.npz", a=[[0, 1, np.inf], [2, 0, 20]])

    def test_clues_and_pred_are_separate(self):
        words = self.run / "words"
        words.write_text("乙乙\n甲甲\n", encoding="utf-8")
        main(
            [
                str(self.run),
                "--prediction",
                str(self.pred),
                "--dictionary",
                str(words),
                "--ordered-charset",
                "--out",
                str(self.out),
            ]
        )
        result = read_json(self.out / "clues.json")
        first, empty = result["lines"]
        self.assertEqual(empty["slots"], [])
        self.assertEqual(first["prediction"], "乙乙")
        self.assertEqual(first["slots"][0]["chars"], "甲乙")
        self.assertEqual(first["slots"][1]["chars"], "乙")
        self.assertEqual(first["spans"][0]["words"], ["乙乙"])
        self.assertEqual(result["inputs"]["prediction"], digest(self.pred))
        self.assertIn("乙乙", (self.out / "summary.txt").read_text(encoding="utf-8"))
        with np.load(self.out / "scores.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["0"], [[0, 1, np.inf], [2, 0, 20]])
            self.assertEqual(arrays["1"].shape, (0, 3))
        plain = make_clues(self.run, self.run / "plain", ordered_charset=True)
        self.assertEqual(plain[0]["slots"], first["slots"])

    def test_bad_alignment(self):
        for guesses in ({"1": "甲甲"}, {"1": "甲", "2": ""}):
            write_json(self.pred, guesses)
            with self.assertRaises(ValueError):
                make_clues(self.run, self.out, prediction=self.pred)
        for key in (None, "no"):
            self.info["lines"][0]["array"] = key
            write_json(self.table, self.info)
            with self.assertRaises(ValueError):
                make_clues(self.run, self.out)
        self.info["lines"][0]["array"] = "a"
        self.info["lines"][1] = self.info["lines"][0] | {"id": "2"}
        write_json(self.table, self.info)
        with self.assertRaises(ValueError):
            make_clues(self.run, self.out)
        self.assertFalse(self.out.exists())

    def test_different_sources_and_transformations(self):
        with self.assertRaises(ValueError):
            make_clues(self.run, self.out, ordered_charset=True, corpus=self.pred)
        with self.assertRaises(ValueError):
            make_clues(self.run, self.out, edges=self.run)
        write_json(self.run / "evidence.json", {})
        with self.assertRaises(ValueError):
            make_clues(self.run, self.out)
        self.assertFalse(self.out.exists())
