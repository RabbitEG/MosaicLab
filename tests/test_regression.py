import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "regression", Path(__file__).resolve().parents[1] / "scripts/regression.py"
)
regression = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regression)


class Regression(unittest.TestCase):
    def test_distance_insert_delete_substitute_unicode(self):
        self.assertEqual(regression.distance("甲乙丙", "甲丙丁"), 2)
        self.assertEqual(regression.distance("", "你好"), 2)
        self.assertEqual(regression.distance("好", "你好"), 1)

    def test_missing_sample_and_empty_line_are_errors(self):
        truth = {"a": {"1": "你好", "2": "世界"}, "b": {"1": "测试"}}
        prediction = {"a": {"1": "你好", "2": ""}}
        cfg = {"groups": {"long": {"b": ["1"]}}}
        r = regression.score(truth, prediction, cfg)
        self.assertEqual(r["overall"]["exact"], 1)
        self.assertEqual(r["overall"]["position_correct"], 2)
        self.assertEqual(r["overall"]["edits"], 4)
        self.assertEqual(r["overall"]["empty"], 2)
        self.assertEqual(r["overall"]["missing"], 1)
        self.assertEqual(r["groups"]["long"]["cer"], 1.0)

    def test_unknown_and_duplicate_groups(self):
        truth = {"a": {"1": "真"}, "b": {"1": "真"}}
        r = regression.score(truth, {"a": {"3": "字"}, "x": {}}, {"duplicates": [["a", "b"]]})
        self.assertEqual(r["extra_samples"], ["x"])
        self.assertEqual(r["extra_lines"], {"a": ["3"]})
        with self.assertRaises(ValueError):
            regression.score(truth, {}, {"groups": {"bad": {"a": ["2"]}}})
        with self.assertRaises(ValueError):
            regression.score(truth, {}, {"groups": {"bad": {"a": ["1", "1"]}}})
        with self.assertRaises(ValueError):
            regression.score({"a": {"1": "一"}, "b": {"1": "二"}}, {}, {"duplicates": [["a", "b"]]})

    def test_html_escapes_and_folds_answers(self):
        truth = {"<sample>": {"<1>": "<script>alert(1)</script>"}}
        pred = {"<sample>": {"<1>": "<script>DIFFERENT</script>"}}
        config = {"groups": {"<group>": {"<sample>": ["<1>"]}}}
        html = regression.render_html(truth, pred, config, {})
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;sample&gt;", html)
        self.assertIn("&lt;group&gt;", html)
        self.assertIn("&lt;1&gt;", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertIn('class="wrong"', html)
        self.assertIn("基线", html)
        self.assertIn('class="missing"', html)
        self.assertNotIn("<details open", html)
        self.assertIn("Content-Security-Policy", html)

    def test_cli_html_and_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            truth = {"a": {"1": "天", "2": "下雨"}}
            (path / "truth.json").write_text(json.dumps(truth, ensure_ascii=False))
            (path / "pred.json").write_text("{}")
            (path / "baseline.json").write_text(json.dumps(truth, ensure_ascii=False))
            subprocess.run(
                [
                    sys.executable,
                    spec.origin,
                    str(path / "truth.json"),
                    str(path / "pred.json"),
                    "--baseline",
                    str(path / "baseline.json"),
                    "--html",
                    str(path / "report.html"),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            report = (path / "report.html").read_text()
            self.assertIn("基线 整句 2/2", report)
            self.assertIn("当前 整句 0/2", report)
            self.assertIn("缺失 2", report)
            self.assertEqual(report.count('class="line"'), 2)

    def test_character_change_diagnostics_and_tails(self):
        truth = {"a": {"1": "abcde", "2": "好", "3": "真"}, "b": {"1": "云"}}
        old = {"a": {"1": "xbcx", "2": "好尾甲"}, "b": {"1": "天"}}
        new = {"a": {"1": "aycz", "2": "好尾乙长"}, "b": {"1": "云"}}
        cfg = {"groups": {"first": {"a": ["1"]}, "other": {"b": ["1"]}}}
        d = regression.compare_to_baseline(truth, new, old, cfg)
        a = d["samples"]["a"]
        self.assertEqual((a["fixed"], a["broken"], a["changed_wrong"]), (1, 1, 1))
        self.assertEqual((a["unchanged_right"], a["unchanged_wrong"]), (2, 2))
        self.assertEqual(
            (a["baseline_tail_chars"], a["current_tail_chars"], a["tail_changed_positions"]),
            (2, 3, 2),
        )
        self.assertEqual((a["baseline_missing_lines"], a["current_missing_lines"]), (1, 1))
        self.assertEqual(d["overall"]["fixed"], 2)
        self.assertEqual(d["groups"]["first"]["broken"], 1)
        self.assertEqual(d["groups"]["other"]["fixed"], 1)
        self.assertEqual(
            [x["category"] for x in d["lines"]["a"]["1"]["changes"]],
            ["fixed", "broken", "changed_wrong"],
        )
        report = regression.render_html(truth, new, cfg, old)
        self.assertIn("改对 2 · 改错 1 · 错换错 1", report)
        self.assertIn("尾部 基线 2 / 当前 3 / 变化 2", report)
        self.assertNotIn("<details open", report)

    def test_diagnostics_empty_rows_and_position_not_alignment(self):
        truth = {"a": {"1": "甲乙丙"}}
        old = {"a": {"1": "甲乙丙"}}
        new = {"a": {"1": "乙丙"}}
        d = regression.compare_to_baseline(truth, new, old)
        self.assertEqual(d["overall"]["broken"], 3)
        self.assertEqual(regression.distance("甲乙丙", "乙丙"), 1)
        self.assertEqual(d["lines"]["a"]["1"]["changes"][-1]["current"], None)

    def test_comparison_in_json_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "truth.json").write_text('{"a":{"1":"甲"}}')
            (path / "old.json").write_text('{"a":{"1":"乙"}}')
            (path / "new.json").write_text('{"a":{"1":"甲"}}')
            run = subprocess.run(
                [
                    sys.executable,
                    spec.origin,
                    str(path / "truth.json"),
                    str(path / "new.json"),
                    "--baseline",
                    str(path / "old.json"),
                    "--out",
                    str(path / "out.json"),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads((path / "out.json").read_text())
            self.assertEqual(data["overall"]["exact"], 1)
            self.assertEqual(data["comparison"]["overall"]["fixed"], 1)
            self.assertIn("改对 1", run.stdout)

    def test_cli_reports_and_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "truth.json").write_text(json.dumps({"图": {"1": "明天"}}, ensure_ascii=False))
            (path / "pred.json").write_text("{}")
            run = subprocess.run(
                [
                    sys.executable,
                    spec.origin,
                    str(path / "truth.json"),
                    str(path / "pred.json"),
                    "--out",
                    str(path / "out.json"),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("整句 0/1", run.stdout)
            self.assertEqual(json.loads((path / "out.json").read_text())["overall"]["cer"], 1.0)


if __name__ == "__main__":
    unittest.main()
