import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaiclab.ballot import run_ballot
from mosaiclab.workflow import digest, read_json, write_json


class BallotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.base = self.root / "base.json"
        self.model1 = self.root / "model1.json"
        self.model2 = self.root / "model2.json"
        self.names = ["one", "multiple", "second", "invalid", "empty", "missing"]
        self.texts = {key: ("" if key == "empty" else "AA") for key in self.names}
        self.evidence = {
            "job_sha256": "same-job",
            "charset": "ABC",
            "lines": [{"id": key, "count": len(self.texts[key])} for key in self.names],
        }
        self.results = {
            "job_sha256": "same-job",
            "lines": [
                {"id": key, "limit": 1.0, "slots": [{} for _ in self.texts[key]]}
                for key in self.names
            ],
        }
        self.arrays = {
            str(i): np.tile([0.0, 1.0, 3.0], (len(self.texts[k]), 1))
            for i, k in enumerate(self.names)
        }
        self.arrays["3"][1, 1] = np.inf
        self.save()
        write_json(
            self.model1,
            {
                "one": ["BA", "BA"],
                "multiple": ["BA", "AA"],
                "second": ["CA", "BA"],
                "invalid": ["AB", "ZA", "AC", "A"],
                "empty": [""],
            },
        )
        write_json(self.model2, {"one": ["CA", "BA"], "multiple": ["BA"], "empty": []})

    def save(self):
        write_json(self.run / "evidence.json", self.evidence)
        write_json(self.run / "results.json", self.results)
        write_json(self.base, self.texts)
        np.savez(self.run / "errors.npz", **self.arrays)

    def test_judges_choose_only_eligible_firsts(self):
        judges = [self.root / f"judge-{i}.json" for i in range(3)]
        for path in judges:
            write_json(path, {"multiple": "BA", "second": "BA", "invalid": "AB", "extra": "noise"})
        write_json(judges[-1], {})
        out = self.root / "voted"
        result = run_ballot(self.run, self.base, [self.model1, self.model2], out, judges=judges)
        self.assertEqual(result["multiple"], "BA")
        self.assertEqual(result["invalid"], "AA")
        self.assertEqual(result["second"], "AA")
        meta = read_json(out / "audit.json")
        self.assertNotIn("extra", meta["judges"][0]["votes"])
        self.assertEqual(meta["lines"][1]["reason"], "endorsed")
        self.assertEqual(meta["lines"][1]["candidates"][0]["judges"], [1, 2])
        for vote in ("AB", "ZA", "AC", "BA"):
            write_json(judges[1], {"multiple": vote if vote != "BA" else "AA"})
            result = run_ballot(
                self.run, self.base, [self.model1, self.model2], self.root / vote, judges=judges
            )
            self.assertEqual(result["multiple"], "AA")

    def test_judge_requires_independent_files_and_valid_votes(self):
        j = self.root / "j.json"
        write_json(j, {"multiple": "BA"})
        other = self.root / "j2.json"
        write_json(other, {"multiple": ["BA"]})
        for votes in ([j], [j, j], [j, other], [j, self.model2]):
            with self.assertRaises(ValueError):
                run_ballot(
                    self.run, self.base, [self.model1, self.model2], self.root / "out", judges=votes
                )

    def test_unique_valid_first_and_all_rejections(self):
        out = self.root / "out"
        result = run_ballot(self.run, self.base, [self.model1, self.model2], out)
        self.assertEqual(result["one"], "BA")
        self.assertEqual(result["multiple"], "AA")
        self.assertEqual(result["second"], "AA")
        self.assertEqual(result["invalid"], "AA")
        self.assertEqual(result["empty"], "")
        self.assertEqual(result["missing"], "AA")
        self.assertEqual(read_json(out / "prediction.json"), result)
        sheet = read_json(out / "review.json")
        self.assertEqual(set(sheet["one"]), {"BA", "AA"})
        self.assertEqual(len(sheet["one"]), 2)
        self.assertEqual(sheet["invalid"], ["AA"])
        audit = read_json(out / "audit.json")
        lines = {row["id"]: row for row in audit["lines"]}
        self.assertEqual(lines["one"]["reason"], "selected")
        self.assertEqual(lines["one"]["eligible_count"], 1)
        first = lines["one"]["candidates"][0]
        self.assertEqual(
            first["sources"],
            [{"model": 1, "rank": 1}, {"model": 1, "rank": 2}, {"model": 2, "rank": 2}],
        )
        self.assertEqual(lines["multiple"]["reason"], "multiple_eligible_candidates")
        self.assertEqual(lines["multiple"]["eligible_count"], 2)
        self.assertEqual(lines["second"]["reason"], "eligible_not_ranked_first")
        self.assertEqual(lines["empty"]["reason"], "unchanged")
        self.assertEqual(lines["missing"]["reason"], "no_eligible_candidate")
        bad = {x["text"]: x for x in lines["invalid"]["candidates"]}
        self.assertEqual(bad["AB"]["misses"][0]["reason"], "unsupported_or_unsampled")
        self.assertIsNone(bad["AB"]["misses"][0]["cost"])
        self.assertEqual(bad["ZA"]["misses"][0]["reason"], "outside_charset")
        self.assertEqual(bad["AC"]["misses"][0]["cost"], 3.0)
        self.assertEqual(bad["AC"]["misses"][0]["reason"], "above_limit")
        self.assertEqual(bad["A"]["misses"][0]["reason"], "missing_character")
        self.assertEqual(audit["job_sha256"], "same-job")
        self.assertEqual(audit["prediction_sha256"], digest(self.base))
        self.assertEqual(audit["evidence_sha256"], digest(self.run / "evidence.json"))
        self.assertEqual(audit["results_sha256"], digest(self.run / "results.json"))
        self.assertEqual(audit["errors_sha256"], digest(self.run / "errors.npz"))
        self.assertEqual(audit["proposals"][1]["sha256"], digest(self.model2))
        json.dumps(audit, allow_nan=False)

    def test_unknown_invalid_model_and_duplicate_file(self):
        for val in ({"unknown": ["AA"]}, {"one": "AA"}, {"one": [1]}, ["AA"]):
            with self.subTest(val=val):
                write_json(self.model1, val)
                with self.assertRaises(ValueError):
                    run_ballot(self.run, self.base, [self.model1], self.root / "out")
                self.assertFalse((self.root / "out").exists())
        write_json(self.model1, {})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run_ballot(self.run, self.base, [self.model1, self.model1.resolve()], self.root / "out")
        with self.assertRaises(ValueError):
            run_ballot(self.run, self.base, [], self.root / "out")

    def test_invalid_measurements_are_rejected_before_output(self):
        variants = ["hash", "line_id", "slot_count", "base", "shape", "nan", "negative", "limit"]
        for variant in variants:
            with self.subTest(variant=variant):
                # setUp-like state is restored after each mutation.
                old_e = json.loads(json.dumps(self.evidence))
                old_r = json.loads(json.dumps(self.results))
                old_t = self.texts.copy()
                old_a = {k: v.copy() for k, v in self.arrays.items()}
                if variant == "hash":
                    self.results["job_sha256"] = "different"
                if variant == "line_id":
                    self.results["lines"][0]["id"] = "other"
                if variant == "slot_count":
                    self.results["lines"][0]["slots"] = []
                if variant == "base":
                    self.texts["one"] = "A"
                if variant == "shape":
                    self.arrays["0"] = np.zeros((1, 3))
                if variant == "nan":
                    self.arrays["0"][0, 0] = np.nan
                if variant == "negative":
                    self.arrays["0"][0, 0] = -1
                if variant == "limit":
                    self.results["lines"][0]["limit"] = -1
                self.save()
                with self.assertRaises(ValueError):
                    run_ballot(self.run, self.base, [self.model1], self.root / "bad")
                self.assertFalse((self.root / "bad").exists())
                self.evidence, self.results, self.texts, self.arrays = old_e, old_r, old_t, old_a
        self.save()

    def test_empty_base_when_no_character_is_eligible(self):
        self.texts["one"] = ""
        self.arrays["0"][0, :] = np.inf
        self.save()
        result = run_ballot(self.run, self.base, [self.model1], self.root / "empty")
        self.assertEqual(result["one"], "")

    def test_cli_and_nonempty_output(self):
        out = self.root / "cli"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mosaiclab.ballot",
                str(self.run),
                str(self.base),
                str(self.model1),
                str(self.model2),
                "--out",
                str(out),
            ],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(read_json(out / "prediction.json")["one"], "BA")
        with self.assertRaises(ValueError):
            run_ballot(self.run, self.base, [self.model1], out)


if __name__ == "__main__":
    unittest.main()
