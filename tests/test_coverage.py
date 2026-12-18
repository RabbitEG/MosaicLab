import unittest

import numpy as np

from mosaiclab.coverage import measure


class Coverage(unittest.TestCase):
    def setUp(self):
        self.lines = [
            dict(id="a", slots=[dict(chars=s) for s in ["丙乙甲", "乙甲", "", "乙", "甲"]])
        ]
        self.values = [np.array([[0, 0, 3], [0, 1, 0], [0, 1, 2], [2, 0, 1], [0, 1, 1]])]
        self.truth = {"a": "甲甲乙丁甲"}

    def check(self, **kwargs):
        return measure(self.lines, "甲乙丙", self.values, self.truth, **kwargs)

    def test_tie_intervals_ignore_nonmembers_and_differ_from_list(self):
        report = self.check(prediction={"a": "乙甲甲乙甲"}, cutoffs=[1, 2, 3])
        s = report["summary"]
        self.assertEqual(s["at"]["1"], dict(listed=1, visual_best=3, visual_worst=2))
        self.assertEqual(s["at"]["2"], dict(listed=2, visual_best=3, visual_worst=3))
        self.assertEqual(s["covered"], 3)
        self.assertEqual(s["correct"], 2)
        self.assertEqual(s["misses"], dict(alphabet=1, excluded=1, ranking=1))
        self.assertEqual(s["median_candidates"], 1)
        self.assertNotIn("甲", str(report))
        self.assertNotIn("correct", self.check()["summary"])

    def test_nontext_characters_can_be_correct_outside_alphabet(self):
        s = self.check(prediction=self.truth)["summary"]
        self.assertEqual((s["exact"], s["reachable"], s["covered"]), (1, 0, 3))
        self.assertEqual(s["misses"], {})
        self.assertEqual(self.check(prediction={"a": ""})["summary"]["correct"], 0)

    def test_incompatible_length_and_bad_parameters(self):
        for params in (
            {"prediction": {"b": ""}},
            {"prediction": {"a": "a"}},
            {"cutoffs": [0]},
            {"cutoffs": []},
        ):
            with self.assertRaises(ValueError):
                self.check(**params)
        self.truth["a"] = "短"
        with self.assertRaises(ValueError):
            self.check()
