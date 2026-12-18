import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaiclab.demo import dejavu_font
from mosaiclab.joint import FontBank, Layout, layout_for, run_joint
from mosaiclab.layouts import load, measure
from mosaiclab.substitute import replacements
from mosaiclab.workflow import digest


class LayoutMeasurements(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = self.root / "image.png"
        Image.new("L", (30, 20), 255).save(self.image)
        self.font = self.root / "font.ttf"
        self.font.write_bytes(b"font")
        self.job_path = self.root / "job.json"
        self.joint_path = self.root / "joint.json"
        self.job = {
            "image": str(self.image),
            "font": str(self.font),
            "charset": "AB",
            "size": 8,
            "mode": "point",
            "grid": {"step": 2, "origin": [0, 0]},
            "lines": [
                {"id": "a", "box": [0, 0, 20, 10], "count": 2},
                {"id": "empty", "box": [0, 10, 20, 20], "count": 2},
            ],
        }
        self.job_path.write_text(json.dumps(self.job))
        self.paths = [
            {"text": "AB", "x": [0, 8], "spaced": [], "offset": 0, "cost": 1.2},
            {"text": "BA", "x": [1, 9], "spaced": [], "offset": 1, "cost": 2.3},
        ]
        rows = []
        for row in self.job["lines"]:
            rows.append(
                {
                    **row,
                    "bg": 255,
                    "fg": 0,
                    "layout": asdict(layout_for(self.job, row)),
                    "candidates": self.paths if row["id"] == "a" else [],
                }
            )
        self.joint = {
            "input_sha256": digest(self.image),
            "font_sha256": digest(self.font),
            "job_sha256": digest(self.job_path),
            "charset": "AB",
            "font_index": 0,
            "mode": "point",
            "grid": self.job["grid"],
            "lines": rows,
        }
        self.write_joint()

    def write_joint(self):
        self.joint_path.write_text(json.dumps(self.joint))

    def fake_replacements(self, *args, **kwargs):
        path = args[8]
        value = 1.123456789 if path["text"] == "AB" else 9.87654321
        return np.array([[value, np.inf], [2.0, 0.0]])

    def run_measure(self, name="out", **kwargs):
        with patch("mosaiclab.layouts.replacements", side_effect=self.fake_replacements):
            return measure(self.job_path, self.joint_path, self.root / name, **kwargs)

    def test_paths_and_raw_scores_round_trip(self):
        meta, arrays = self.run_measure()
        self.assertEqual(meta["lines"][0]["candidates"], self.paths)
        self.assertEqual(arrays[0].shape, (2, 2, 2))
        self.assertEqual(arrays[1].shape, (0, 2, 2))
        self.assertEqual(arrays[0][0, 0, 0], 1.123456789)
        self.assertEqual(arrays[0][1, 0, 0], 9.87654321)
        loaded, restored = load(self.root / "out")
        self.assertEqual(loaded, meta)
        for actual, expected in zip(restored, arrays, strict=True):
            np.testing.assert_array_equal(actual, expected)
        limited, vals = self.run_measure("limited", k=1)
        self.assertEqual(len(limited["lines"][0]["candidates"]), 1)
        self.assertEqual(vals[0].shape, (1, 2, 2))

    def test_rejects_source_and_score_tampering(self):
        self.run_measure()
        archive = self.root / "out/scores.npz"
        archive.write_bytes(archive.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "scores hash"):
            load(self.root / "out")
        self.run_measure("out2")
        self.image.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "image hash"):
            load(self.root / "out2")
        with self.assertRaisesRegex(ValueError, "input hash"):
            self.run_measure("out3")

    def test_metadata_matches_source_paths_and_line_ids(self):
        self.run_measure()
        manifest = self.root / "out/layouts.json"
        original = json.loads(manifest.read_text())
        for change in ("paths", "ids", "charset"):
            data = json.loads(json.dumps(original))
            if change == "paths":
                data["lines"][0]["candidates"].reverse()
            elif change == "ids":
                data["lines"][0]["id"], data["lines"][1]["id"] = (
                    data["lines"][1]["id"],
                    data["lines"][0]["id"],
                )
            else:
                data["charset"] = "BA"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "metadata"):
                load(self.root / "out")

    @unittest.skipUnless(importlib.util.find_spec("freetype"), "requires FreeType")
    def test_cli_real_replacements(self):
        font = dejavu_font()
        if font is None:
            self.skipTest("requires DejaVu Sans")
        self.job["font"] = str(font)
        self.job["lines"] = self.job["lines"][:1]
        self.job["lines"][0]["count"] = 1
        self.job["lines"][0]["box"] = [0, 0, 6, 10]
        self.job_path.write_text(json.dumps(self.job))
        run_joint(self.job_path, self.root / "joint_run", k=2)
        joint_path = self.root / "joint_run/joint.json"
        joint = json.loads(joint_path.read_text())
        row = joint["lines"][0]
        self.assertEqual(len(row["candidates"]), 2)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mosaiclab.layouts",
                str(self.job_path),
                str(joint_path),
                "--out",
                str(self.root / "real"),
                "--k",
                "2",
            ],
            check=True,
        )
        meta, arrays = load(self.root / "real")
        self.assertEqual(meta["lines"][0]["candidates"], row["candidates"])
        with Image.open(self.image) as source:
            image = source.convert("RGB")
        for i, path in enumerate(row["candidates"]):
            expected = replacements(
                image,
                row["box"],
                joint["grid"],
                joint["mode"],
                row["bg"],
                row["fg"],
                FontBank(font, joint["font_index"], joint["charset"]),
                Layout(**row["layout"]),
                path,
            )
            np.testing.assert_array_equal(arrays[0][i], expected)

    def test_invalid_geometry_path_and_options(self):
        self.joint["lines"][0]["box"][2] = 21
        self.write_joint()
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.run_measure()
        self.joint["lines"][0]["box"][2] = 20
        self.joint["lines"][0]["candidates"][0]["x"] = [0]
        self.write_joint()
        with self.assertRaisesRegex(ValueError, "candidate"):
            self.run_measure()
        for opts in ({"k": 0}, {"tolerance": float("nan")}, {"tolerance": -1}):
            with self.assertRaises(ValueError):
                self.run_measure(**opts)


if __name__ == "__main__":
    unittest.main()
