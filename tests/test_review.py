import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaiclab.review import run_review
from mosaiclab.workflow import digest, read_json, write_json


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"
        self.table_dir = self.run / "substitute"
        self.table_dir.mkdir(parents=True)
        self.proposal = self.root / "proposal.json"
        self.chars = "甲乙丙丁?？□*"
        self.pred = {"one": "甲甲", "bad": "甲甲", "no": "乙", "empty": "", "same": "丁"}
        rows = []
        matrices = {}
        for key, value in self.pred.items():
            row = {"id": key, "text": value}
            if value:
                row["array"] = key
                matrices[key] = np.full((len(value), len(self.chars)), 5.0)
                for i, char in enumerate(value):
                    matrices[key][i, self.chars.index(char)] = 0
            rows.append(row)
        matrices["one"][0, self.chars.index("乙")] = 1.0
        matrices["one"][1, self.chars.index("丙")] = 0.2
        matrices["bad"][0, self.chars.index("乙")] = 0.1
        matrices["bad"][1, self.chars.index("丙")] = 1.01
        self.meta = {"charset": self.chars, "lines": rows}
        self.matrices = matrices
        self.save()

    def save(self):
        write_json(self.run / "prediction.json", self.pred)
        write_json(self.table_dir / "substitutions.json", self.meta)
        np.savez(self.table_dir / "deltas.npz", **self.matrices)

    def run_case(self, proposal, name="out", **kwargs):
        write_json(self.proposal, proposal)
        output = self.root / name
        result = run_review(self.run, self.proposal, output, **kwargs)
        return result, read_json(output / "audit.json"), read_json(output / "prediction.json")

    def test_atomic_line_acceptance_and_audit(self):
        result, audit, saved = self.run_case(
            {"one": "乙丙", "bad": "乙丙", "empty": "", "same": "丁"}
        )
        self.assertEqual(
            result, {"one": "乙丙", "bad": "甲甲", "no": "乙", "empty": "", "same": "丁"}
        )
        self.assertEqual(saved, result)
        by_id = {r["id"]: r for r in audit["lines"]}
        self.assertEqual(
            [by_id[k]["decision"] for k in self.pred],
            ["accepted", "rejected", "no_proposal", "unchanged", "unchanged"],
        )
        self.assertEqual(by_id["one"]["changes"][0]["after_cost"], 1.0)
        self.assertEqual(by_id["bad"]["changes"][1]["reasons"], ["above_limit"])
        self.assertEqual(by_id["bad"]["changes"][0]["reasons"], ["within_limit"])
        self.assertEqual(audit["prediction_sha256"], digest(self.run / "prediction.json"))
        self.assertEqual(audit["proposals_sha256"], digest(self.proposal))
        self.assertEqual(
            audit["substitutions_sha256"], digest(self.table_dir / "substitutions.json")
        )
        self.assertEqual(audit["deltas_sha256"], digest(self.table_dir / "deltas.npz"))
        json.dumps(audit, allow_nan=False)

    def test_reject_placeholder_missing_and_nonfinite(self):
        self.matrices["one"][0, self.chars.index("甲")] = np.inf
        self.matrices["one"][0, self.chars.index("乙")] = 0.1
        self.matrices["bad"][0, self.chars.index("?")] = 0
        self.matrices["same"][0, self.chars.index("丙")] = np.inf
        self.save()
        result, audit, _ = self.run_case({"one": "乙甲", "bad": "?甲", "same": "丙", "no": "Z"})
        self.assertEqual(result, self.pred)
        changes = {r["id"]: r["changes"][0] for r in audit["lines"] if r["changes"]}
        self.assertEqual(changes["one"]["reasons"], ["before_not_finite"])
        self.assertIsNone(changes["one"]["before_cost"])
        self.assertIn("placeholder", changes["bad"]["reasons"])
        self.assertEqual(changes["same"]["reasons"], ["after_not_finite"])
        self.assertIsNone(changes["same"]["after_cost"])
        self.assertEqual(changes["no"]["reasons"], ["after_not_in_charset"])

    def test_all_placeholder_forms_are_rejected_even_at_zero_cost(self):
        for char in "?？□*":
            with self.subTest(char=char):
                self.matrices["one"][0, self.chars.index(char)] = 0
                self.save()
                result, audit, _ = self.run_case({"one": char + "甲"}, name="out_" + str(ord(char)))
                self.assertEqual(result, self.pred)
                self.assertIn("placeholder", audit["lines"][0]["changes"][0]["reasons"])

    def test_missing_original_glyph_and_length_mismatch(self):
        self.pred["no"] = "Z"
        self.save()
        result, audit, _ = self.run_case({"no": "乙", "one": "乙", "empty": "甲"})
        self.assertEqual(result, self.pred)
        changes = {r["id"]: r["changes"][0] for r in audit["lines"] if r["changes"]}
        self.assertEqual(changes["no"]["reasons"], ["before_not_in_charset"])
        self.assertEqual(changes["one"]["reasons"], ["length_mismatch"])
        self.assertEqual(changes["empty"]["reasons"], ["length_mismatch"])
        self.assertIsNone(changes["empty"]["before_cost"])

    def test_invalid_inputs_fail_before_creating_output(self):
        for proposal in ({"unknown": "甲"}, {"one": 123}):
            with self.subTest(proposal=proposal):
                write_json(self.proposal, proposal)
                with self.assertRaises(ValueError):
                    run_review(self.run, self.proposal, self.root / "out")
                self.assertFalse((self.root / "out").exists())
        write_json(self.proposal, {})
        for limit in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                run_review(self.run, self.proposal, self.root / "out", limit)
        self.meta["lines"][0]["text"] = "甲"
        self.save()
        with self.assertRaises(ValueError):
            run_review(self.run, self.proposal, self.root / "out")
        self.meta["lines"][0]["text"] = "甲甲"
        self.matrices["one"] = np.array([[0]])
        self.save()
        with self.assertRaises(ValueError):
            run_review(self.run, self.proposal, self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_cli_and_fresh_output(self):
        write_json(self.proposal, {"one": "乙丙"})
        out = self.root / "cli"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mosaiclab.review",
                str(self.run),
                str(self.proposal),
                "--out",
                str(out),
                "--limit",
                "0.5",
            ],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(read_json(out / "prediction.json"), self.pred)
        with self.assertRaises(ValueError):
            run_review(self.run, self.proposal, out)


if __name__ == "__main__":
    unittest.main()
