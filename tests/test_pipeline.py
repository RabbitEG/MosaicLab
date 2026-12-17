import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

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
