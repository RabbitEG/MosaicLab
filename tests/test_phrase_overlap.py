import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from phrase_overlap import phrase_weights, visual_overlap


class VisualOverlapTests(unittest.TestCase):
    def test_matches_original_formula_and_symmetric(self):
        costs = np.array([[0, 1, np.inf], [2, 0, 1], [1000, np.inf, 500]])
        weights = np.exp(-0.8 * costs)
        weights /= weights.sum(axis=1, keepdims=True).clip(0.001)
        expected = np.log((weights @ weights.T * 3).clip(1e-12))
        actual = visual_overlap(costs)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(actual, actual.T)
        self.assertTrue(np.isfinite(actual).all())

    def test_empty_and_no_evidence_never_generate_nan(self):
        self.assertEqual(visual_overlap(np.empty((0, 4))).shape, (0, 0))
        np.testing.assert_allclose(visual_overlap(np.empty((2, 0))), math.log(1e-12))
        np.testing.assert_allclose(visual_overlap(np.full((3, 2), np.inf)), math.log(1e-12))
        with self.assertRaises(ValueError):
            visual_overlap([[0, -1]])
        with self.assertRaises(ValueError):
            visual_overlap([[0, np.nan]])
        with self.assertRaises(ValueError):
            visual_overlap([0, 1])


class PhraseTests(unittest.TestCase):
    def test_match_weights_halo_and_metadata(self):
        text = "甲乙丙丁戊甲乙丙丁戊"
        sim = np.full((10, 10), -10.0)
        for i in (1, 2, 3):
            sim[i, i + 5] = sim[i + 5, i] = 2.0
        weights, matches = phrase_weights(sim, text, list("甲乙丙丁戊"))
        self.assertEqual(matches, [dict(left=2, right=7, length=3, score=7.8)])
        self.assertEqual(weights.dtype, np.float32)
        np.testing.assert_array_equal(weights, weights.T)
        np.testing.assert_allclose(
            [weights[i, i + 5] for i in range(5)], [0.15, 0.39, 0.39, 0.39, 0.15]
        )
        self.assertEqual(set(matches[0]), {"left", "right", "length", "score"})
        self.assertIsInstance(matches[0]["score"], float)

    def test_threshold_and_unsupported_characters(self):
        text = "甲乙丙甲乙丙"
        below = np.full((6, 6), -10.0)
        for i in range(3):
            below[i, i + 3] = 1.89
        weights, matches = phrase_weights(below, text, "甲乙丙")
        self.assertEqual(matches, [])
        self.assertFalse(weights.any())
        for i in range(3):
            below[i, i + 3] = 2.0
        weights, matches = phrase_weights(below, text, "甲乙丙")
        self.assertEqual(matches, [dict(left=1, right=4, length=3, score=7.8)])
        self.assertFalse(phrase_weights(below, text, "甲丙")[1])

    def test_inclusive_threshold_and_weight_cap(self):
        text = "甲乙丙甲乙丙"
        sim = np.full((6, 6), -10.0)
        for i in range(3):
            sim[i, i + 3] = 1.9
        weights, matches = phrase_weights(sim, text, "甲乙丙")
        self.assertEqual(matches, [dict(left=1, right=4, length=3, score=7.5)])
        np.testing.assert_allclose([weights[i, i + 3] for i in range(3)], 0.3)
        for i in range(3):
            sim[i, i + 3] = 100
        weights, _ = phrase_weights(sim, text, "甲乙丙")
        np.testing.assert_allclose([weights[i, i + 3] for i in range(3)], 0.95)

    def test_empty_and_invalid_similarity(self):
        weights, matches = phrase_weights(np.empty((0, 0)), "", [])
        self.assertEqual(weights.shape, (0, 0))
        self.assertEqual(weights.dtype, np.float32)
        self.assertEqual(matches, [])
        with self.assertRaises(ValueError):
            phrase_weights(np.zeros((2, 3)), "甲乙", "甲乙")
        with self.assertRaises(ValueError):
            phrase_weights(np.array([[np.nan]]), "甲", "甲")
        with self.assertRaises(ValueError):
            phrase_weights(np.zeros((1, 1)), "甲", ["甲乙"])


if __name__ == "__main__":
    unittest.main()
