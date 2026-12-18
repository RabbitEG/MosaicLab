import importlib.util
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

spec = importlib.util.spec_from_file_location(
    "point_adapt", Path(__file__).resolve().parents[1] / "scripts" / "point_mixture.py"
)
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)


class AdaptiveTests(unittest.TestCase):
    def test_other_lines_weight_configurations_and_target_does_not(self):
        target = np.array([[[0.0, 4.0]], [[4.0, 0.0]]])
        support_a = np.array([[[0.0, 0.0]], [[10.0, 10.0]]])
        support_b = support_a[::-1].copy()
        a = pm.adaptive_scores([target, support_a], [0, 0])[0]
        b = pm.adaptive_scores([target, support_b], [0, 0])[0]
        self.assertTrue(a[0, 0] < a[0, 1])
        self.assertTrue(b[0, 1] < b[0, 0])
        # The target's own evidence does not change its weights.
        inverted = target[:, :, ::-1]
        changed = pm.adaptive_scores([inverted, support_a], [0, 0])[0]
        np.testing.assert_allclose(changed, a[:, ::-1])
        different_evidence = np.array([[[0.0, 8.0]], [[2.0, 8.0]]])
        changed = pm.adaptive_scores([different_evidence, support_a], [0, 0])[0]
        weight0 = 1 / (1 + np.exp(-3.5))
        expected = -np.log(
            weight0 * np.exp(-different_evidence[0])
            + (1 - weight0) * np.exp(-different_evidence[1])
        )
        np.testing.assert_allclose(changed, expected, rtol=1e-6)

    def test_prior_missing_observations_and_numerical_limits(self):
        target = np.array([[[0.0, np.inf], [np.inf, np.inf]], [[0.0, np.inf], [np.inf, np.inf]]])
        empty = np.full((2, 2, 2), np.inf)
        scores = pm.adaptive_scores([target, empty], [-1000, 0])
        self.assertTrue(scores[0][0, 0] == 0)
        self.assertTrue(np.isinf(scores[0][0, 1]) and np.isinf(scores[0][1]).all())
        self.assertTrue(np.isinf(scores[1]).all())
        self.assertTrue((scores[0] >= 0).all())
        with self.assertRaises(ValueError):
            pm.adaptive_scores([target], [0, np.nan])

    def test_adapt_runs_all_gamma_configurations(self):
        meta = {
            "charset": "AB",
            "lines": [
                {
                    "size": 4,
                    "count": 1,
                    "sampling": {
                        "left": 0,
                        "baseline": 4,
                        "advance": 4,
                        "sample_radius": 1,
                        "points": [[1, 2, 4, 4]],
                    },
                }
            ],
        }
        atlas = np.full((2, 10, 10), 128, np.uint8)
        atlas[1] = 32
        with (
            mock.patch.object(pm, "_freetype", return_value=mock.Mock(Face=lambda *a, **k: None)),
            mock.patch.object(pm, "atlas_for", return_value=(atlas, np.ones(2, bool), -2, -5)),
            mock.patch.object(pm, "adaptive_scores", wraps=pm.adaptive_scores) as mix,
        ):
            result = pm.compute(
                meta,
                np.full((10, 10), 127, np.uint8),
                "unused",
                sizes=(0,),
                hints=("none",),
                shifts=((0, 0),),
                adapt=True,
            )
        self.assertTrue(mix.call_args.args[0][0].shape == (3, 1, 2))
        self.assertTrue(result[0][0, 0] < result[0][0, 1])


class StreamingTests(unittest.TestCase):
    def test_streaming_matches_stacked_for_both_modes(self):
        def line(points):
            return {
                "size": 4,
                "count": 2,
                "sampling": {
                    "left": 0,
                    "baseline": 4,
                    "advance": 4,
                    "sample_radius": 1,
                    "points": points,
                },
            }

        meta = {
            "charset": "ABC",
            "lines": [
                line([[1, 2, 4, 4], [5, 2, 8, 4]]),
                line([[1, 2, 4, 8]]),
                line([]),
            ],
        }
        image = np.full((12, 12), 255, np.uint8)
        image[3:5, 3:5] = 127
        image[3:5, 7:9] = 200
        image[7:9, 3:5] = 80

        def atlas(face, chars, size, hint, xs, ys):
            values = np.zeros((3, 14, 14), np.uint8)
            values[0] = int(70 + size * 10)
            values[1] = 180 if hint == "light" else 50
            return values, np.array([True, True, False]), -3, -6

        kwargs = {"sizes": (0, 1), "hints": ("none", "light"), "shifts": ((0, 0), (0.5, 0))}
        with (
            mock.patch.object(pm, "_freetype", return_value=mock.Mock(Face=lambda *a, **k: None)),
            mock.patch.object(pm, "atlas_for", side_effect=atlas),
        ):
            for adapt in (False, True):
                with self.subTest(adapt=adapt):
                    with mock.patch.object(pm, "MATRIX_ELEMENT_LIMIT", 10**9):
                        stacked = pm.compute(meta, image, "unused", adapt=adapt, **kwargs)
                    with mock.patch.object(pm, "MATRIX_ELEMENT_LIMIT", 0):
                        streamed = pm.compute(meta, image, "unused", adapt=adapt, **kwargs)
                    for expected, actual in zip(stacked, streamed, strict=True):
                        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
