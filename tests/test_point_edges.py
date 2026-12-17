import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

script = Path(__file__).resolve().parents[1] / "scripts" / "point_edges.py"
if not script.is_file() or not script.with_name("point_mixture.py").is_file():
    raise unittest.SkipTest("standalone scripts not included in this distribution")
spec = importlib.util.spec_from_file_location("point_edges", script)
edges = importlib.util.module_from_spec(spec)
spec.loader.exec_module(edges)


class PointEdgesTests(unittest.TestCase):
    def test_fixed_prior_and_likelihood(self):
        self.assertAlmostEqual(float(np.exp(edges.fixed_weights()).sum()), 1)
        obs = np.array([0.0, 100.0, 255.0], np.float32)
        pred = np.array([[0, 100, 255], [255, 0, 0]], np.float32)
        ll = edges.log_likelihood(obs, pred, np.zeros_like(pred), 16, 1)
        self.assertGreater(ll[0], ll[1])
        self.assertTrue(np.isfinite(ll).all())

    def test_pixel_bounds_and_interpolation(self):
        atlas = np.array([[[0, 100], [200, 240]]], np.uint8)
        value = edges.sample(atlas, np.array([0.0]), np.array([0.0]), 0.5, 0.5, 0, 0)
        self.assertEqual(float(value[0, 0]), 135.0)
        with self.assertRaisesRegex(ValueError, "outside atlas"):
            edges.sample(atlas, np.array([-1.0]), np.array([0.0]), 0, 0, 0, 0)
        with self.assertRaisesRegex(ValueError, "outside atlas"):
            edges.sample(atlas, np.array([1.0]), np.array([0.0]), 0, 0, 0, 0)

    def test_no_observations_never_needs_freetype(self):
        meta = {
            "charset": "AB",
            "lines": [
                {
                    "count": 1,
                    "size": 4,
                    "sampling": {"points": [], "left": 0, "baseline": 4, "advance": 4},
                }
            ],
        }
        with mock.patch.object(edges._pm, "_freetype", side_effect=AssertionError("rendered")):
            scores = edges.compute(meta, np.full((10, 10), 255, np.uint8), "unused")
        self.assertTrue(np.isinf(scores[0]).all())

    def test_fractional_size_missing_glyph_and_empty_slot(self):
        meta = {
            "charset": "AB",
            "lines": [
                {
                    "count": 2,
                    "size": 4.5,
                    "sampling": {
                        "points": [[1, 2, 4, 4]],
                        "left": 0,
                        "baseline": 3,
                        "advance": 4,
                        "sample_radius": 1,
                    },
                }
            ],
        }

        def atlas(face, chars, size, hint, xs, ys):
            self.assertEqual(size, 4.5)
            return np.zeros((2, 12, 12), np.uint8), np.array([True, False]), -4, -5

        fake_ft = mock.Mock(Face=mock.Mock(return_value=object()))
        with (
            mock.patch.object(edges._pm, "_freetype", return_value=fake_ft),
            mock.patch.object(edges._pm, "atlas_for", side_effect=atlas),
        ):
            scores = edges.compute(meta, np.full((10, 10), 255, np.uint8), "unused")[0]
        self.assertTrue(np.isfinite(scores[0, 0]))
        self.assertTrue(np.isinf(scores[0, 1]))
        self.assertTrue(np.isinf(scores[1]).all())

    def test_image_bounds_rejected(self):
        row = {
            "count": 1,
            "size": 4,
            "sampling": {
                "points": [[1, 1, 0, 0]],
                "left": 0,
                "baseline": 3,
                "advance": 4,
                "sample_radius": 1,
            },
        }
        with self.assertRaisesRegex(ValueError, "outside image"):
            edges.slots_for(row, np.full((8, 8), 255, np.uint8))

    def test_output_format_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "job.json"
            run = root / "run"
            run.mkdir()
            img = root / "image.png"
            font = root / "font.bin"
            out = root / "out"
            Image.new("RGB", (8, 8), "white").save(img)
            font.write_bytes(b"font")
            line = {"id": "line", "count": 1, "size": 4}
            meta = {"charset": "AB", "lines": [line]}
            for path in (job, run / "evidence.json", run / "errors.npz"):
                path.write_bytes(b"fixture")
            ft = mock.Mock(version=mock.Mock(return_value=(2, 13, 0)))
            with (
                mock.patch.object(edges._pm, "validate", return_value=({}, meta, img, font)),
                mock.patch.object(
                    edges, "compute", return_value=[np.array([[1.0, np.inf]], np.float32)]
                ),
                mock.patch.object(edges._pm, "_freetype", return_value=ft),
            ):
                edges.main([str(job), str(run), str(out)])
            with np.load(out / "edges.npz", allow_pickle=False) as archive:
                self.assertEqual(archive["charset"].item(), "AB")
                self.assertEqual(archive["line_ids"].tolist(), ["line"])
                self.assertEqual(archive["0"].shape, (1, 2))
                self.assertTrue(np.isinf(archive["0"][0, 1]))
            record = json.loads((out / "provenance.json").read_text())
            self.assertEqual(record["job_sha256"], edges._pm.digest(job))
            self.assertEqual(record["parameters"]["edge_factor"], 0.4)


if __name__ == "__main__":
    unittest.main()
