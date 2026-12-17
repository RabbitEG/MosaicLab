import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location(
    "point_mixture", Path(__file__).resolve().parents[1] / "scripts" / "point_mixture.py"
)
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)


class PointMixtureTests(unittest.TestCase):
    def test_point_loss_uses_all_points_and_contamination(self):
        a = pm.point_loss([[0, 0], [0, 100], [255, 0]], [[0, 0]])
        assert a[0] < a[1] < a[2]
        assert np.isfinite(a).all()
        with self.assertRaises(ValueError):
            pm.point_loss([0], [0], 0)
        with self.assertRaises(ValueError):
            pm.point_loss([0], [0], 1, 0)

    def test_mixture_is_likelihood_average_and_missing_remains_missing(self):
        result = pm.mix_scores([[0.0, np.inf], [2.0, np.inf]])
        assert np.isclose(result[0], -np.log((1 + np.exp(-2)) / 2))
        assert np.isinf(result[1])

    def test_whole_cell_geometry_and_nonbinary_gray(self):
        image = np.full((16, 16), 215, dtype=np.uint8)
        row = {
            "count": 2,
            "sampling": {
                "left": 0.5,
                "baseline": 6.5,
                "advance": 4.5,
                "sample_radius": 1,
                "points": [[1, 2, 4, 4], [6, 2, 8, 8]],
            },
        }
        slots = pm.geometry(row, image)
        assert slots[0][0].tolist() == [0.0]
        assert slots[1][0].tolist() == [1.0]
        assert slots[0][2].tolist() == [40]
        assert slots[1][2].tolist() == [40]

    def test_fractional_sampling_interpolates(self):
        atlas = np.array([[[0, 100], [200, 240]]], dtype=np.uint8)
        value = pm.sample_atlas(atlas, np.array([0.0]), np.array([0.0]), 0.5, 0.5, 0, 0)
        assert np.isclose(value[0, 0], 135)

    def test_optional_freetype_and_empty_slot(self):
        with mock.patch.dict(sys.modules, {"freetype": None}):
            with self.assertRaisesRegex(ImportError, "optional freetype-py"):
                pm._freetype()
            assert np.isfinite(pm.point_loss([1], [1]))
        meta = {
            "charset": "AB",
            "lines": [
                {
                    "size": 4,
                    "count": 1,
                    "sampling": {"points": [], "left": 0, "baseline": 4, "advance": 4},
                }
            ],
        }
        with mock.patch.object(pm, "_freetype", side_effect=AssertionError("unnecessary render")):
            result = pm.compute(meta, np.ones((10, 10)), "unused")
        assert np.isinf(result[0]).all()

    def test_noninteger_size_uses_freetype_fractional_size(self):
        face = mock.Mock()
        face.get_char_index.return_value = 0
        fake_ft = mock.Mock(FT_LOAD_RENDER=1, FT_LOAD_NO_HINTING=2)
        with mock.patch.object(pm, "_freetype", return_value=fake_ft):
            atlas, supported, _, _ = pm.atlas_for(face, "AB", 4.5, "none", [0], [0])
        face.set_char_size.assert_called_once_with(0, 288, 72, 72)
        assert atlas.shape[0] == 2 and not supported.any()

    def test_empty_observation_and_missing_glyph(self):
        meta = {
            "charset": "AB",
            "font_index": 0,
            "lines": [
                {
                    "size": 3.5,
                    "count": 2,
                    "sampling": {
                        "left": 0.0,
                        "baseline": 3.0,
                        "advance": 4.0,
                        "sample_radius": 1,
                        "points": [[1, 2, 4, 4]],
                    },
                }
            ],
        }
        image = np.full((10, 10), 255, dtype=np.uint8)

        def fake_atlas(face, chars, size, hint, xs, ys):
            assert size == 3.5
            return np.zeros((2, 10, 10), np.uint8), np.array([True, False]), -2, -5

        with (
            mock.patch.object(
                pm, "_freetype", return_value=mock.Mock(Face=mock.Mock(return_value=object()))
            ),
            mock.patch.object(pm, "atlas_for", side_effect=fake_atlas),
        ):
            result = pm.compute(
                meta, image, "unused", sizes=(0.0,), hints=("none",), shifts=((0.0, 0.0),)
            )
        assert np.isfinite(result[0][0, 0])
        assert np.isinf(result[0][0, 1])
        assert np.isinf(result[0][1]).all()

    def test_validate_hash_rows_and_charset(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        image = tmp_path / "i.png"
        font = tmp_path / "f.bin"
        jobpath = tmp_path / "job.json"
        run = tmp_path / "run"
        Image.new("RGB", (8, 8), "white").save(image)
        font.write_bytes(b"font fixture")
        run.mkdir()
        line = {
            "id": "L",
            "box": [0, 0, 8, 8],
            "count": 1,
            "sampling": {"points": [], "left": 0, "baseline": 0, "advance": 4},
        }
        job = {
            "mode": "samples",
            "image": "i.png",
            "font": "f.bin",
            "charset": "AB",
            "size": 4,
            "lines": [line],
        }
        jobpath.write_text(json.dumps(job), encoding="utf-8")
        evidence = {
            "mode": "samples",
            "charset": "AB",
            "charset_size": 2,
            "font_index": 0,
            "job_sha256": pm.digest(jobpath),
            "font_sha256": pm.digest(font),
            "input_sha256": pm.digest(image),
            "image_size": [8, 8],
            "lines": [{**line, "size": 4}],
        }
        path = run / "evidence.json"
        path.write_text(json.dumps(evidence), encoding="utf-8")
        np.savez(run / "errors.npz", **{"0": np.zeros((1, 2))})
        assert pm.validate(jobpath, run)[1]["charset"] == "AB"
        evidence["charset"] = "BA"
        path.write_text(json.dumps(evidence), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "charset"):
            pm.validate(jobpath, run)
        evidence["charset"] = "AB"
        evidence["lines"][0]["id"] = "wrong"
        path.write_text(json.dumps(evidence), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "id mismatch"):
            pm.validate(jobpath, run)
        image.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "input hash"):
            pm.validate(jobpath, run)


if __name__ == "__main__":
    unittest.main()
