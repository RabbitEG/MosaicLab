import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaiclab.workflow import read_json, write_json

spec = importlib.util.spec_from_file_location(
    "pipeline", Path(__file__).resolve().parents[1] / "scripts/pipeline.py"
)
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


class Pipeline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.job = self.base / "job.json"
        self.out = self.base / "out"
        self.args = [str(self.job), "--out", str(self.out)]

    def test_votes_require_joint_and_two_inputs(self):
        flags = ["--vote", "a", "--vote", "b"]
        write_json(self.job, {"mode": "point"})
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            pipeline.options(self.args + flags[:2])
        self.assertEqual(pipeline.options(self.args + flags).vote, [Path("a"), Path("b")])
        write_json(self.job, {"mode": "samples"})
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            pipeline.options(self.args + flags)

    def test_vote_after_joint(self):
        write_json(self.job, {"mode": "point"})

        def fake_layout(a, root):
            root.mkdir()
            write_json(root / "prediction.json", {"x": "甲"})
            table = root.parent / "substitute"
            table.mkdir()
            write_json(
                table / "substitutions.json",
                dict(charset="甲乙", limit=1, lines=[dict(id="x", text="甲", array="m")]),
            )
            np.savez(table / "deltas.npz", m=[[0, 1]])
            return root

        args = list(self.args)
        for i in ("a", "b"):
            path = self.base / i
            write_json(path, {"x": "乙"})
            args += ["--vote", str(path)]
        with patch.object(pipeline, "run_layout", fake_layout):
            pipeline.main(args)
        self.assertEqual(read_json(self.out / "prediction.json"), {"x": "乙"})
        self.assertEqual(read_json(self.out / "pipeline.json")["final"], "consensus")
        self.assertTrue((self.out / "consensus/audit.json").exists())

    def test_proposal_requires_fixed_mode_and_accepts_repeated_inputs(self):
        proposal1, proposal2 = self.base / "one.json", self.base / "two.json"
        flags = ["--proposal", str(proposal1), "--proposal", str(proposal2)]
        for mode in ("mean", "point"):
            write_json(self.job, {"mode": mode})
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                pipeline.options(self.args + flags)
            opts = pipeline.options(self.args + ["--fixed"] + flags)
            self.assertEqual(opts.proposal, [proposal1, proposal2])
        write_json(self.job, {"mode": "samples"})
        opts = pipeline.options(self.args + flags)
        self.assertTrue(opts.fixed)
        self.assertEqual(opts.proposal, [proposal1, proposal2])

    def test_fixed_ballot_follows_terms_and_preserves_measurements(self):
        write_json(self.job, {"mode": "samples"})
        proposal1, proposal2 = self.base / "one.json", self.base / "two.json"
        write_json(proposal1, {"1": ["乙乙"]})
        write_json(proposal2, {"1": ["丙丙", "乙乙"]})
        wordlist = self.base / "words.txt"
        wordlist.write_text("乙甲\n", encoding="utf-8")
        info = {"charset": "甲乙丙", "job_sha256": "job", "lines": [{"id": "1", "count": 2}]}
        results = {
            "job_sha256": "job",
            "lines": [{"id": "1", "limit": 1, "slots": [{}, {}], "top": [{"text": "甲甲"}]}],
        }
        matrix = np.array([[0.0, 0.5, 5.0], [0.0, 0.5, 5.0]])

        def fake_export(folder, meta, errors, scores):
            folder.mkdir()
            write_json(folder / "evidence.json", meta)
            write_json(folder / "results.json", scores)
            np.savez(folder / "errors.npz", **{"0": matrix})

        def fake_terms(folder, wordfile, out):
            self.assertEqual(folder, self.out / "fixed")
            out.mkdir()
            write_json(out / "prediction.json", {"1": "乙甲"})

        args = self.args + [
            "--wordlist",
            str(wordlist),
            "--proposal",
            str(proposal1),
            "--proposal",
            str(proposal2),
        ]
        with (
            patch.object(pipeline, "measure", return_value=(info, [matrix])),
            patch.object(pipeline, "model", return_value=None),
            patch.object(pipeline, "rank", return_value=results),
            patch.object(pipeline, "export", side_effect=fake_export),
            patch.object(pipeline, "run_terms", side_effect=fake_terms),
        ):
            pipeline.main(args)
        self.assertEqual(read_json(self.out / "fixed/prediction.json"), {"1": "甲甲"})
        self.assertEqual(read_json(self.out / "terms/prediction.json"), {"1": "乙甲"})
        self.assertEqual(read_json(self.out / "ballot/prediction.json"), {"1": "乙乙"})
        self.assertEqual(read_json(self.out / "prediction.json"), {"1": "乙乙"})
        audit = read_json(self.out / "ballot/audit.json")
        self.assertEqual(audit["lines"][0]["original"], "乙甲")
        self.assertEqual(audit["lines"][0]["eligible_count"], 1)
        stages = read_json(self.out / "pipeline.json")
        self.assertEqual([s["name"] for s in stages["stages"]], ["fixed", "terms", "ballot"])
        self.assertEqual(stages["final"], "ballot")

    def test_routing_and_validation(self):
        for mode, width, k, fixed in (
            ("samples", False, 3, True),
            ("point", True, 4, False),
            ("mean", False, 40, False),
        ):
            job = {"mode": mode}
            if width:
                job["width_first"] = {}
            write_json(self.job, job)
            opts = pipeline.options(self.args)
            self.assertEqual((opts.fixed, opts.k), (fixed, k))
            bad_args = ["--causal", str(self.base)] if fixed else ["--wordlist", "some-file"]
            if mode == "point":
                self.assertIsNotNone(pipeline.options(self.args + bad_args).wordlist)
            else:
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    pipeline.options(self.args + bad_args)

    def test_refinement_follows_masked_and_checks_dependencies(self):
        flag = ["--refine-notices"]
        bert = ["--bert", str(self.base)]
        write_json(self.job, {"mode": "point"})
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            pipeline.options(self.args + flag + bert)
        write_json(self.job, {"mode": "point", "width_first": {"latin": False, "schedule": True}})
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            pipeline.options(self.args + flag)
        a = pipeline.options(self.args + flag + bert)
        with (
            patch.object(pipeline, "run_joint"),
            patch.object(pipeline, "run_substitute"),
            patch.object(pipeline, "model_step") as step,
            patch("mosaiclab.date_consistency.check_dates"),
        ):
            latest = pipeline.run_layout(a, self.out / "joint")
        self.assertEqual(latest, self.out / "refined")
        self.assertEqual(
            [call.args[1] for call in step.call_args_list], ["masked_local.py", "notice_local.py"]
        )
        self.assertIn(self.out / "masked/prediction.json", step.call_args_list[-1].args)

    def test_auto_schedule_uses_decision_in_manifest(self):
        write_json(self.job, {"mode": "point", "width_first": {"schedule": "auto"}})
        a = pipeline.options(self.args + ["--refine-notices", "--bert", str(self.base)])
        joint = self.out / "joint"
        joint.mkdir(parents=True)
        for selected in (True, False):
            write_json(joint / "joint.json", {"width_first": {"schedule": selected}})
            with (
                patch.object(pipeline, "run_joint"),
                patch.object(pipeline, "run_substitute"),
                patch.object(pipeline, "model_step") as step,
                patch("mosaiclab.date_consistency.check_dates") as dates,
            ):
                latest = pipeline.run_layout(a, joint)
            self.assertEqual(dates.called, selected)
            self.assertEqual(latest.name, "refined" if selected else "masked")
            self.assertEqual("--notices" in step.call_args_list[0].args, selected)
            self.assertEqual(step.call_count, 2 if selected else 1)

    def test_mean_context_check_uses_previous_output(self):
        write_json(self.job, {"mode": "mean"})
        flags = ["--context-check"]
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            pipeline.options(self.args + flags)
        a = pipeline.options(self.args + flags + ["--bert", str(self.base)])
        with (
            patch.object(pipeline, "run_joint"),
            patch.object(pipeline, "run_substitute"),
            patch.object(pipeline, "model_step") as step,
        ):
            last = pipeline.run_layout(a, self.out / "joint")
        self.assertEqual(last, self.out / "context")
        self.assertEqual(step.call_count, 2)
        self.assertIn("--context-check", step.call_args.args)
        self.assertIn(self.out / "masked/prediction.json", step.call_args.args)
        write_json(self.job, {"mode": "point"})
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            pipeline.options(self.args + flags + ["--bert", str(self.base)])

    def test_stages_and_provenance(self):
        write_json(self.job, {"mode": "point"})
        a = self.args + [
            "--causal",
            str(self.base),
            "--bert",
            str(self.base),
            "--sensitivity",
            ".1",
        ]

        def joint(job, out, **kw):
            out.mkdir()
            write_json(out / "prediction.json", {"1": "甲"})

        def substitute(job, scores, table, **kw):
            self.assertEqual(kw["prediction"], self.out / "causal/prediction.json")
            table.mkdir()
            slots = [
                dict(position=1, rank_changed=True, tied=False, gain_winners=["甲", "乙", "乙"])
            ]
            write_json(table / "substitutions.json", dict(lines=[dict(id="1", slots=slots)]))

        def step(options, script, *cmd):
            out = cmd[cmd.index("--out") + 1]
            out.mkdir()
            text = "乙" if script == "rerank_local.py" else "丙"
            write_json(out / "prediction.json", {"1": text})

        with (
            patch.object(pipeline, "run_joint", joint),
            patch.object(pipeline, "run_substitute", substitute),
            patch.object(pipeline, "model_step", step),
        ):
            pipeline.main(a)
        self.assertEqual(read_json(self.out / "prediction.json"), {"1": "丙"})
        self.assertEqual(read_json(self.out / "review.json")[0]["prediction"], "丙")
        audit = read_json(self.out / "pipeline.json")
        self.assertEqual([s["name"] for s in audit["stages"]], ["joint", "causal", "masked"])
        self.assertNotIn(str(self.base), json.dumps(audit))
        with self.assertRaises(ValueError):
            pipeline.main(a)


if __name__ == "__main__":
    unittest.main()
