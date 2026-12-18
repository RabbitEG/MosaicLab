import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import span_proposals as span


class SpanTests(unittest.TestCase):
    def setUp(self):
        self.vocab = {"[CLS]": 0, "[SEP]": 1, "[MASK]": 2, "A": 3, "B": 4, "C": 5}
        self.data = dict(
            text="AAA",
            seq=np.array([3, 3, 1, 3]),
            off=np.array([0, 1, 3]),
            end=np.array([2, 2, 3]),
            alpha="ABC",
            token=np.array([3, 4, 5]),
            M=np.array([[0, 0.2, np.inf], [0, 10, 0.1], [0, 0.2, 0.1]]),
            weights=[1.0, 2.0],
        )

    @staticmethod
    def scorer(paths, seq, offsets, token, vocab):
        logits, owners, positions = [], [], []
        for owner, ((start, _), word, _, _) in enumerate(paths):
            for j, char in enumerate(word):
                if char < 0:
                    logits.append([0.0, 2.0, 1.5])
                    owners.append(owner)
                    positions.append(start + j)
        return np.array(logits), owners, positions

    def test_span_search_honors_penalties_and_separators(self):
        result = span._search(self.data, self.vocab, 3, 3, self.scorer)
        self.assertTrue(result)
        for entry in result:
            start = entry["i"]
            self.assertEqual(entry["old"], self.data["text"][start : start + len(entry["new"])])
            self.assertNotEqual(entry["old"], entry["new"])
            self.assertLessEqual(start + len(entry["new"]), self.data["end"][start])
            for j, c in enumerate(entry["new"], start):
                self.assertTrue(np.isfinite(self.data["M"][j, self.data["alpha"].index(c)]))
        self.assertTrue(any(item["new"] == "B" for item in result))
        self.assertTrue(any(len(item["source"]) >= 2 for item in result))
        # Two separately generated paths may contribute the same reduced edit.
        for item in result:
            self.assertTrue(all(len(source) == 4 for source in item["source"]))

    def test_no_eligible_spans_needs_no_model(self):
        self.data["end"] = np.zeros(3, dtype=int)
        result = span._search(self.data, self.vocab, 3, 5, lambda *a: self.fail("unexpected"))
        self.assertEqual(result, [])

    def test_rejects_cross_separator_or_nonfinite_baseline(self):
        self.data["end"][0] = 3
        with self.assertRaisesRegex(ValueError, "separator"):
            span._search(self.data, self.vocab, 3, 3, self.scorer)
        self.data["end"][0] = 2
        self.data["M"][1, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "baseline"):
            span._search(self.data, self.vocab, 3, 3, self.scorer)

    def test_validates_scales_and_alphabet(self):
        for bad in ([0], [float("nan")], [1, 1]):
            self.data["weights"] = bad
            with self.assertRaises(ValueError):
                span._search(self.data, self.vocab, 3, 3, self.scorer)
        self.data["weights"] = [1]
        self.data["alpha"] = "ABA"
        with self.assertRaises(ValueError):
            span._search(self.data, self.vocab, 3, 3, self.scorer)


if __name__ == "__main__":
    unittest.main()
