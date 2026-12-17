import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaiclab.consensus import run_consensus
from mosaiclab.workflow import digest, read_json, write_json


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "substitute"
        self.folder.mkdir()
        self.base = self.root / "prediction.json"
        self.paths = [self.root / f"model{i}.json" for i in range(1, 5)]
        self.original = {"line": "AAAA", "other": "A", "empty": ""}
        self.table = {
            "charset": "ABC",
            "limit": 1.0,
            "lines": [
                {"id": "line", "text": "AAAA", "array": "l"},
                {"id": "other", "text": "A", "array": "o"},
                {"id": "empty", "text": ""},
            ],
        }
        self.matrices = {
            "l": np.array([[0, 1, 3], [0, 1.01, 3], [0, 2, np.inf], [0, 2, 3]]),
            "o": np.array([[0, 0.5, 3]]),
        }
        self.save()
        write_json(self.paths[0], {"line": "BBCZ", "other": "B"})
        write_json(self.paths[1], {"line": "BBCZ", "other": "B"})
        write_json(self.paths[2], {"line": "A", "other": "A", "foreign": "other image"})
        write_json(self.paths[3], {"other": "A"})

    def save(self):
        write_json(self.folder / "substitutions.json", self.table)
        write_json(self.base, self.original)
        np.savez(self.folder / "deltas.npz", **self.matrices)

    def run_case(self, paths, name="out"):
        out = self.root / name
        result = run_consensus(self.folder, self.base, paths, out)
        return result, read_json(out / "audit.json")

    def test_majority_and_all_visual_rejection_reasons(self):
        result, audit = self.run_case(self.paths[:3])
        self.assertEqual(result, {"line": "BAAA", "other": "B", "empty": ""})
        self.assertEqual(read_json(self.root / "out/prediction.json"), result)
        line = next(r for r in audit["lines"] if r["id"] == "line")
        self.assertEqual(
            [r["reason"] for r in line["positions"]],
            ["accepted", "above_limit", "unsupported_or_unsampled", "outside_charset"],
        )
        self.assertEqual(line["positions"][0]["cost"], 1.0)
        self.assertEqual(line["positions"][0]["votes"], 2)
        self.assertEqual(line["positions"][0]["voters"], [1, 2])
        self.assertEqual(line["positions"][1]["cost"], 1.01)
        self.assertIsNone(line["positions"][2]["cost"])
        self.assertIsNone(line["positions"][3]["cost"])
        self.assertEqual(
            audit["proposals"][2]["length_mismatches"], [{"id": "line", "expected": 4, "actual": 1}]
        )
        self.assertEqual(audit["proposals"][2]["extra_lines"], ["foreign"])
        self.assertEqual(audit["prediction_sha256"], digest(self.base))
        self.assertEqual(audit["substitutions_sha256"], digest(self.folder / "substitutions.json"))
        self.assertEqual(audit["deltas_sha256"], digest(self.folder / "deltas.npz"))
        self.assertEqual(audit["proposals"][0]["sha256"], digest(self.paths[0]))
        json.dumps(audit, allow_nan=False)

    def test_strict_majority_counts_all_files_including_abstentions(self):
        result, audit = self.run_case(self.paths)
        self.assertEqual(result, self.original)
        self.assertEqual(audit["model_count"], 4)
        self.assertEqual(next(r for r in audit["lines"] if r["id"] == "line")["positions"], [])
        self.assertIn("line", audit["proposals"][3]["missing_lines"])
        result, _ = self.run_case(self.paths[:1], name="one")
        self.assertEqual(result, self.original)

    def test_same_contents_separate_files_allowed_but_duplicate_file_forbidden(self):
        self.assertEqual(self.paths[0].read_bytes(), self.paths[1].read_bytes())
        result, _ = self.run_case(self.paths[:2])
        self.assertEqual(result["line"], "BAAA")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run_consensus(self.folder, self.base, [self.paths[0], self.paths[0]], self.root / "dup")
        hardlink = self.root / "same-file.json"
        os.link(self.paths[0], hardlink)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run_consensus(self.folder, self.base, [self.paths[0], hardlink], self.root / "dup")
        self.assertFalse((self.root / "dup").exists())

    def test_no_matching_line_and_bad_proposals_rejected(self):
        for model in ({"foreign": "A"}, {"line": 4}, ["A"]):
            with self.subTest(model=model):
                write_json(self.paths[0], model)
                with self.assertRaises(ValueError):
                    run_consensus(self.folder, self.base, self.paths[:1], self.root / "bad")
                self.assertFalse((self.root / "bad").exists())
        with self.assertRaises(ValueError):
            run_consensus(self.folder, self.base, [], self.root / "bad")

    def test_invalid_metadata_and_matrix_fail_before_output(self):
        for case in ("ids", "length", "shape", "nan", "negative", "limit"):
            with self.subTest(case=case):
                table = json.loads(json.dumps(self.table))
                original = self.original.copy()
                matrices = {k: v.copy() for k, v in self.matrices.items()}
                if case == "ids":
                    self.original["extra"] = "A"
                if case == "length":
                    self.original["line"] = "A"
                if case == "shape":
                    self.matrices["l"] = np.zeros((3, 3))
                if case == "nan":
                    self.matrices["l"][0, 0] = np.nan
                if case == "negative":
                    self.matrices["l"][0, 0] = -1
                if case == "limit":
                    self.table["limit"] = -1
                self.save()
                with self.assertRaises(ValueError):
                    run_consensus(self.folder, self.base, self.paths[:2], self.root / "bad")
                self.assertFalse((self.root / "bad").exists())
                self.table, self.original, self.matrices = table, original, matrices
        self.save()

    def test_cli_and_fresh_output(self):
        out = self.root / "cli"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mosaiclab.consensus",
                str(self.folder),
                str(self.base),
                str(self.paths[0]),
                str(self.paths[1]),
                "--out",
                str(out),
            ],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(read_json(out / "prediction.json")["line"], "BAAA")
        with self.assertRaises(ValueError):
            run_consensus(self.folder, self.base, self.paths[:2], out)


if __name__ == "__main__":
    unittest.main()
