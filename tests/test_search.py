import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaiclab.search import BigramLM, search


class SearchTest(unittest.TestCase):
    def test_all_scores_against_exhaustive(self):
        chars = "甲乙丙"
        lm = BigramLM(chars, ["甲乙甲", "丙甲丙", "甲丙", "丙乙", "甲A乙"])
        rng = np.random.default_rng(81)
        for n in range(1, 5):
            for _ in range(10):
                errors = rng.uniform(0, 5, (n, len(chars)))
                errors[rng.random(errors.shape) < 0.2] = np.inf
                expected = []
                for path in itertools.product(range(len(chars)), repeat=n):
                    vals = errors[np.arange(n), path]
                    if not np.isfinite(vals).all() or (vals > 4).any():
                        continue
                    cost = -0.5 * ((vals / 2) ** 2).sum()
                    positions = (-1,) + path + (-1,)
                    for a, b in zip(positions, positions[1:]):
                        cost += lm.transition(np.array([a]), np.array([b]))[0, 0]
                    expected.append((float(cost), "".join(chars[j] for j in path)))
                expected.sort(reverse=True)
                actual = search(errors, chars, limit=4, scale=2, k=5, lm=lm)
                self.assertEqual([x["text"] for x in actual], [s for _, s in expected[:5]])
                np.testing.assert_allclose(
                    [x["score"] for x in actual], [v for v, _ in expected[:5]]
                )

    def test_pixel_only_ties_and_limits(self):
        errors = np.array([[0, 0, 1], [2, 2, np.inf]])
        actual = search(errors, "甲乙丙", limit=2, scale=1, k=20)
        self.assertEqual(len(actual), 6)
        self.assertEqual(len(set(x["text"] for x in actual)), 6)
        self.assertEqual([x["score"] for x in actual], [-2, -2, -2, -2, -2.5, -2.5])
        self.assertEqual(search([[0, np.inf], [3, 4]], "甲乙", limit=2, scale=1), [])

    def test_model_ties_and_full_candidate_retention(self):
        lm = BigramLM("甲乙丙", [])
        actual = search(np.zeros((2, 3)), "甲乙丙", limit=0, scale=1, k=20, lm=lm)
        self.assertEqual(len(actual), 9)
        self.assertEqual(len(set(x["text"] for x in actual)), 9)
        np.testing.assert_allclose([x["score"] for x in actual], actual[0]["score"])

    def test_input_validation(self):
        bad = [
            ([], "甲", 1, 1, 3),
            ([[1, 2]], "甲甲", 1, 1, 3),
            ([[np.nan]], "甲", 1, 1, 3),
            ([[-1]], "甲", 1, 1, 3),
            ([[1]], "甲", 1, 0, 3),
            ([[1]], "甲", np.inf, 1, 3),
            ([[1]], "甲", 1, 1, 0),
        ]
        for errors, chars, limit, scale, k in bad:
            with self.subTest(errors=errors), self.assertRaises(ValueError):
                search(errors, chars, limit=limit, scale=scale, k=k)
        with self.assertRaises(ValueError):
            BigramLM("甲", "甲")
        with self.assertRaises(ValueError):
            search([[0]], "甲", limit=1, scale=1, lm=BigramLM("乙", []))

    def test_legacy_model(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.npz"
            # Indices represent GB2312's first character and the sentinel.
            np.savez_compressed(p, x=[6774, 0], y=[0, 6774], v=[4, 4])
            chars = "啊龘"
            # Use a symbol actually represented by index zero in GB2312.
            gb0 = bytes((176, 161)).decode("gb2312")
            chars = gb0 + "龘"
            model = BigramLM.from_legacy(chars, p)
            result = search([[0, 0]], chars, limit=0, scale=1, lm=model)
            self.assertEqual(result[0]["text"], gb0)
            self.assertGreater(result[0]["score"], result[1]["score"])


if __name__ == "__main__":
    unittest.main()
