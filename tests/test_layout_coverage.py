import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from mosaiclab.joint import layout_for
from mosaiclab.layout_coverage import measure
from mosaiclab.workflow import digest


class LayoutCoverageTests(unittest.TestCase):
    def setUp(self):
        self.lines = [
            {"id": "split", "count": 2, "candidates": [{}, {}]},
            {"id": "whole", "count": 2, "candidates": [{}, {}]},
            {"id": "empty", "count": 2, "candidates": []},
        ]
        self.matrices = [
            np.array(
                [
                    [[21.0, 22.0, np.inf], [0.0, 22.0, np.inf]],
                    [[22.0, 0.0, 0.0], [22.0, 21.0, 22.0]],
                ]
            ),
            np.array(
                [[[22.0, 0.0, np.inf], [22.0, 0.0, np.inf]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
            ),
            np.empty((0, 2, 3)),
        ]
        self.truth = {"split": "AB", "whole": "AB", "empty": "CA"}

    def test_union_does_not_claim_whole_path(self):
        report = measure(self.lines, "ABC", self.matrices, self.truth, 21)
        summary = report["summary"]
        self.assertEqual((summary["lines"], summary["characters"]), (3, 6))
        self.assertEqual((summary["first"]["covered"], summary["first"]["complete"]), (2, 0))
        self.assertEqual((summary["union"]["covered"], summary["union"]["complete"]), (4, 2))
        self.assertEqual(summary["common_path"]["complete"], 1)
        self.assertAlmostEqual(summary["first"]["mean_candidates"], 4 / 6)
        self.assertEqual(summary["first"]["median_candidates"], 1)
        self.assertAlmostEqual(summary["union"]["mean_candidates"], 11 / 6)
        self.assertEqual(summary["union"]["median_candidates"], 2.5)
        self.assertEqual(report["lines"]["split"]["common_paths"], [])
        self.assertEqual(report["lines"]["whole"]["common_paths"], [2])
        positions = report["lines"]["split"]["positions"]
        self.assertEqual([pos["paths"] for pos in positions], [[1], [2]])
        self.assertEqual([pos["union_count"] for pos in positions], [3, 2])
        self.assertEqual(report["lines"]["empty"]["common_paths"], [])
        self.assertEqual(
            [pos["union_count"] for pos in report["lines"]["empty"]["positions"]], [0, 0]
        )
        self.assertNotIn("AB", json.dumps(report))

    def test_absent_alphabet_letter_and_bad_inputs(self):
        self.truth["split"] = "AZ"
        result = measure(self.lines, "ABC", self.matrices, self.truth)
        self.assertFalse(result["lines"]["split"]["positions"][1]["union_covered"])
        for limit in (-1, float("nan"), float("inf"), True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                measure(self.lines, "ABC", self.matrices, self.truth, limit)
        for truth in ({"split": "A"}, {**self.truth, "whole": "A"}, {**self.truth, "whole": ""}):
            with self.subTest(truth=truth), self.assertRaises(ValueError):
                measure(self.lines, "ABC", self.matrices, truth)
        with self.assertRaises(ValueError):
            measure(self.lines, "ABC", self.matrices[:-1], self.truth)

    def test_cli_loads_bundle_writes_file_and_refuses_overwrite_or_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "layouts"
            bundle.mkdir()
            image, font = root / "image.png", root / "font.ttf"
            Image.new("RGB", (30, 30), "white").save(image)
            font.write_bytes(b"font")
            rows = [
                {"id": row["id"], "box": [0, i * 10, 20, i * 10 + 10], "count": 2}
                for i, row in enumerate(self.lines)
            ]
            job = {
                "mode": "point",
                "image": str(image),
                "font": str(font),
                "charset": "ABC",
                "size": 8,
                "grid": {"step": 2, "origin": [0, 0]},
                "lines": rows,
            }
            job_path = root / "job.json"
            job_path.write_text(json.dumps(job))
            paths = [
                {"text": "AB", "x": [0, 8], "offset": 0, "spaced": [], "cost": 1},
                {"text": "BA", "x": [0, 8], "offset": 0, "spaced": [], "cost": 2},
            ]
            joint_rows, measured_rows = [], []
            for row in rows:
                candidates = [] if row["id"] == "empty" else paths
                layout = asdict(layout_for(job, row))
                layout["offsets"] = list(layout["offsets"])
                joint_rows.append(
                    {**row, "bg": 255, "fg": 0, "layout": layout, "candidates": candidates}
                )
                measured_rows.append({"id": row["id"], "count": 2, "candidates": candidates})
            joint = {
                "input_sha256": digest(image),
                "font_sha256": digest(font),
                "job_sha256": digest(job_path),
                "charset": "ABC",
                "font_index": 0,
                "mode": "point",
                "grid": job["grid"],
                "lines": joint_rows,
            }
            joint_path = root / "joint.json"
            joint_path.write_text(json.dumps(joint))
            inputs = {
                name: {"path": str(file), "sha256": digest(file)}
                for name, file in (
                    ("job", job_path),
                    ("joint", joint_path),
                    ("image", image),
                    ("font", font),
                )
            }
            np.savez(bundle / "scores.npz", **{str(i): a for i, a in enumerate(self.matrices)})
            meta = {
                "charset": "ABC",
                "lines": measured_rows,
                "inputs": inputs,
                "k": 4,
                "tolerance": 0.5,
                "scores_sha256": digest(bundle / "scores.npz"),
            }
            (bundle / "layouts.json").write_text(json.dumps(meta))
            reference = root / "truth.json"
            reference.write_text(json.dumps(self.truth))
            out = root / "report.json"
            command = [
                sys.executable,
                "-m",
                "mosaiclab.layout_coverage",
                str(bundle),
                str(reference),
                "--out",
                str(out),
                "--limit",
                "21",
            ]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(out.read_text())
            self.assertEqual(result["summary"]["union"]["complete"], 2)
            self.assertEqual(result["inputs"]["layouts"], digest(bundle / "layouts.json"))
            self.assertEqual(result["inputs"]["scores"], digest(bundle / "scores.npz"))
            self.assertEqual(result["inputs"]["reference"], digest(reference))
            original = out.read_bytes()
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(out.read_bytes(), original)
            image.write_bytes(b"modified")
            other = root / "other.json"
            command[command.index(str(out))] = str(other)
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertFalse(other.exists())


if __name__ == "__main__":
    unittest.main()
