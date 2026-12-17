import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

from mosaiclab import reflow
from mosaiclab.joint import Layout, _Projection
from mosaiclab.renderer import GlyphAtlas
from mosaiclab.workflow import digest


class ReflowRulesTests(unittest.TestCase):
    def test_ending_prefix_and_numbered_list_punctuation(self):
        self.assertEqual(reflow.ending_prefix("1、示例（甲a乙）"), "甲")
        for text in ("甲a乙", "（甲乙）", "（a甲乙）", "（甲ab乙）", "（甲a乙）后"):
            with self.subTest(text=text):
                self.assertIsNone(reflow.ending_prefix(text))
        words = {"甲": {"丙": None, "丁": None}}
        out = reflow.propose_endings("1、示例（甲a乙）", "2、下一项", words)
        self.assertEqual([v["text"] for v in out], ["1、示例（甲丙）；", "1、示例（甲丁）；"])
        self.assertEqual(out[0]["phrase"], "甲丙")
        self.assertEqual(out[0]["rule"], "next_list_item")
        self.assertEqual(out[0]["position"], len("1、示例（甲a乙）") - 2)
        single = reflow.propose_endings("示例（甲a乙）", "后续", words)
        self.assertEqual(single[0]["text"], "示例（甲丙）。")
        self.assertEqual(single[0]["punctuation"], "。")
        self.assertEqual(single[0]["rule"], "end_of_sentence")
        self.assertEqual(reflow.propose_endings("无括号", "", words), [])
        self.assertEqual(reflow.propose_endings("示例（甲a乙）", "", {}), [])

    def test_ending_dictionary_filters_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "dictionary"
            file.write_text(
                "\ufeff# 注释\n甲丙\t1\n甲丁\t2\n甲丙\t9\n乙丁\t3\n甲A\n甲丙丁\n", encoding="utf-8"
            )
            words = reflow.read_endings([file], {"甲"})
            self.assertEqual(list(words["甲"]), ["丙", "丁"])
            self.assertNotIn("乙", words)
            self.assertEqual(reflow.read_endings([Path(folder) / "missing"], set()), {})

    def test_ascii_initials_via_reflow_and_choose(self):
        initial = {"甲": "a", "乙": "b", "丙": "c"}
        proposals = reflow.propose_initials("前aXc后", ["甲乙丙"], initial)
        self.assertEqual(proposals, [{"text": "前aBc后", "position": 2, "phrase": "甲乙丙"}])
        self.assertEqual(reflow.choose("old", []), ("old", "no_scored_proposal"))
        self.assertEqual(
            reflow.choose("old", [{"measurement": None}]), ("old", "no_scored_proposal")
        )

        def row(text, delta, ink):
            return {"text": text, "measurement": {"score": 0}, "delta": delta, "ink_delta": ink}

        self.assertEqual(reflow.choose("old", [row("new", 2, 2)]), ("new", "accepted"))
        self.assertEqual(reflow.choose("old", [row("new", 2.01, 0)]), ("old", "insufficient_fit"))
        self.assertEqual(reflow.choose("old", [row("new", 0, 2.01)]), ("old", "insufficient_fit"))
        self.assertEqual(
            reflow.choose("old", [row("b", 1, 0), row("a", 0, 0)]), ("old", "competing_proposals")
        )
        self.assertEqual(
            reflow.choose("old", [row("b", 1.01, 0), row("a", 0, 0)]), ("a", "accepted")
        )
        for kwargs in (
            {"max_delta": -1},
            {"min_gap": -1},
            {"min_gap": float("nan")},
            {"max_delta": float("inf")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                reflow.choose("old", [], **kwargs)


class ReflowAtlasTests(unittest.TestCase):
    def setUp(self):
        bits = np.array(
            [
                [[1, 0, 0, 1], [1, 1, 1, 1], [1, 0, 0, 1], [0, 0, 0, 0]],
                [[0, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]],
                np.zeros((4, 4)),
            ],
            dtype=np.float32,
        )
        self.atlas = GlyphAtlas(bits, np.array([4, 2, 4]), (0, 0), np.array([True, True, False]))
        self.bank = SimpleNamespace(chars="ABC", get=lambda *args: self.atlas)
        self.layout = Layout(
            size=4,
            advance=4,
            baseline=0,
            phases=1,
            sigma=0.1,
            width_sigma=0.125,
            beam=64,
            slack=1,
            category_weight=0,
            run_bonus=0,
        )

    def projection(self, text, offset=0, gap=None):
        # Independently paint characters to a pixel canvas, then sample each grid point.
        canvas = np.zeros((4, 21), np.float32)
        pen = offset
        for j, char in enumerate(text):
            if gap == j:
                pen += 2
            idx = self.bank.chars.index(char)
            width = int(self.atlas.advances[idx])
            canvas[:, pen : pen + width] += self.atlas.ink[idx, :, :width]
            pen += width
        obs = canvas[:, ::3].T
        cfg = replace(self.layout, gap=2 if gap is not None else 0)
        return _Projection(self.bank, cfg, obs, np.arange(4), 3, "point")

    def test_real_atlas_adjacent_widths_offset_and_reranking(self):
        proj = self.projection("BBA")
        try:
            path = {"offset": 0, "spaced": []}
            good = reflow.score_layout(proj, [0, 0, 9, 4], 0, "BBA", path, False)
            bad = reflow.score_layout(proj, [0, 0, 9, 4], 0, "ABB", path, False)
            self.assertAlmostEqual(good["visual"], 0)
            self.assertAlmostEqual(good["width"], 0)
            self.assertEqual(good["x"], [0, 2, 4])
            self.assertGreater(bad["visual"], good["visual"])
            proj2 = self.projection("BBA", offset=1)
            try:
                shifted = reflow.score_layout(
                    proj2, [0, 0, 10, 4], 0, "BBA", {"offset": 1, "spaced": []}, False
                )
                self.assertAlmostEqual(shifted["score"], 0)
                self.assertEqual(shifted["x"], [1, 3, 5])
            finally:
                proj2.clear()
        finally:
            proj.clear()

    def test_optional_spacing_preserves_other_positions(self):
        proj = self.projection("BBB", gap=1)
        try:
            result = reflow.score_layout(
                proj, [0, 0, 9, 4], 0, "BBB", {"offset": 0, "spaced": [1]}, False
            )
            self.assertEqual(result["x"], [0, 4, 6])
            self.assertAlmostEqual(result["score"], 0)
        finally:
            proj.clear()

    def test_missing_and_invalid_glyph_and_far_offset(self):
        proj = self.projection("BBA")
        try:
            path = {"offset": 0, "spaced": []}
            self.assertIsNone(reflow.score_layout(proj, [0, 0, 7, 4], 0, "XBA", path, False))
            self.assertIsNone(reflow.score_layout(proj, [0, 0, 7, 4], 0, "CBA", path, False))
            self.assertIsNone(
                reflow.score_layout(
                    proj, [0, 0, 7, 4], 0, "BBA", {"offset": -999, "spaced": []}, False
                )
            )
        finally:
            proj.clear()

    def test_shared_columns_summed_and_half_end(self):
        cfg = SimpleNamespace(phases=1, sigma=1, width_sigma=0.25, size=4, advance=4, gap=0)
        glyphs = np.zeros((2, 3, 1), np.float32)
        glyphs[0, :, 0] = [1, 2, 0]
        glyphs[1, :, 0] = [0, 3, 4]
        # First two glyphs have widths 1 and 2 while period is 3: both write
        # into the same output slice. Correct accumulation yields [1,5,4].
        obs = np.zeros((11, 1), np.float32)
        obs[3:6, 0] = [1, 5, 4]
        proj = SimpleNamespace(
            cfg=cfg,
            bank=SimpleNamespace(chars="A。"),
            text="A。",
            valid=[True, True],
            widths=[1.0, 2.0],
            period=3,
            pad=3,
            cols=3,
            obs=obs,
            edges=(),
            shrink=0,
            project=lambda phase: glyphs,
        )
        result = reflow.score_layout(
            proj, [0, 0, 2, 4], 0, "A。", {"offset": 0, "spaced": []}, True
        )
        self.assertAlmostEqual(result["visual"], 0)
        self.assertTrue(result["half_end"])
        self.assertAlmostEqual(result["width"], 2)
        self.assertEqual(result["x"], [0, 1])
        ordinary = reflow.score_layout(
            proj, [0, 0, 2, 4], 0, "A。", {"offset": 0, "spaced": []}, False
        )
        self.assertAlmostEqual(ordinary["width"], 4)

    def test_remeasurement_orders_competing_proposals(self):
        proj = self.projection("BBA")
        record = {
            "box": [0, 0, 7, 4],
            "candidates": [{"offset": 0, "spaced": []}],
            "layout": {},
            "bg": 0,
            "fg": 255,
        }
        props = [{"text": "ABB"}, {"text": "BBA"}]
        with (
            mock.patch.object(reflow, "FontBank", return_value=self.bank),
            mock.patch.object(reflow, "Layout", return_value=self.layout),
            mock.patch.object(reflow, "_observations", return_value=(None, 0, None)),
            mock.patch.object(reflow, "_Projection", return_value=proj),
        ):
            base, measured = reflow.measure_alternatives(
                None, record, {"step": 3, "origin": [0, 0]}, "unused", 0, "ABB", props, False
            )
        self.assertGreater(base["visual"], measured[1]["measurement"]["visual"])
        self.assertLess(measured[1]["delta"], measured[0]["delta"])
        self.assertEqual(reflow.choose("ABB", measured)[0], "BBA")
        self.assertEqual(
            reflow.measure_alternatives(
                None, {"candidates": []}, None, None, 0, "ABB", props, False
            ),
            (None, []),
        )


class ReflowCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / "image.png"
        self.font = self.root / "font.bin"
        self.job = self.root / "job.json"
        self.joint = self.root / "joint.json"
        self.pred = self.root / "prediction.json"
        self.rime = self.root / "rime"
        Image.new("RGB", (12, 12), "white").save(self.image)
        self.font.write_bytes(b"synthetic font")
        self.rime.write_text("甲\ta\n乙\tba\n丙\tca\n", encoding="utf-8")
        self.job.write_text(
            json.dumps({"mode": "point", "font": "font.bin", "image": "image.png"}),
            encoding="utf-8",
        )
        self.manifest = {
            "mode": "point",
            "width_first": {"half_end": False},
            "charset": "甲乙丙aXbcB",
            "job_sha256": digest(self.job),
            "font_sha256": digest(self.font),
            "input_sha256": digest(self.image),
            "font_index": 0,
            "grid": {"step": 3, "origin": [0, 0]},
            "lines": [{"id": "s", "count": 3, "candidates": []}],
        }
        self.save_manifest()
        self.pred.write_text(json.dumps({"s": ""}), encoding="utf-8")

    def save_manifest(self):
        self.joint.write_text(json.dumps(self.manifest, ensure_ascii=False), encoding="utf-8")

    def test_actual_cli_empty_candidate_hashes_and_archive_isolation(self):
        output = self.root / "out"
        argv = [
            sys.executable,
            "-m",
            "mosaiclab.reflow",
            str(self.job),
            str(self.joint),
            str(self.pred),
            "--out",
            str(output),
            "--rime",
            str(self.rime),
        ]
        env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}
        before = {
            p.name: digest(p) for p in [self.job, self.joint, self.pred, self.image, self.font]
        }
        result = subprocess.run(argv, capture_output=True, text=True, env=env, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((output / "prediction.json").read_text()), {"s": ""})
        audit = json.loads((output / "audit.json").read_text())
        self.assertEqual(audit["lines"][0]["reason"], "no_scored_proposal")
        self.assertEqual(audit["inputs"]["job_sha256"], digest(self.job))
        self.assertEqual(audit["inputs"]["joint_sha256"], digest(self.joint))
        self.assertEqual(audit["inputs"]["prediction_sha256"], digest(self.pred))
        self.assertEqual(audit["inputs"]["rime_sha256"], digest(self.rime))
        saved = {p.name: digest(p) for p in (output / "prediction.json", output / "audit.json")}
        again = subprocess.run(argv, capture_output=True, text=True, env=env, check=False)
        self.assertNotEqual(again.returncode, 0)
        self.assertEqual(
            saved, {p.name: digest(p) for p in (output / "prediction.json", output / "audit.json")}
        )
        self.assertEqual(
            before,
            {p.name: digest(p) for p in [self.job, self.joint, self.pred, self.image, self.font]},
        )
        self.font.write_bytes(b"tampered")
        argv[argv.index(str(output))] = str(self.root / "failed")
        failure = subprocess.run(argv, capture_output=True, text=True, env=env, check=False)
        self.assertNotEqual(failure.returncode, 0)
        self.assertIn("任务、字体或图像与测量不符", failure.stderr)
        self.assertFalse((self.root / "failed").exists())

    def test_hash_mode_ids_and_lengths_rejected(self):
        for key in ("job_sha256", "font_sha256", "input_sha256"):
            with self.subTest(key=key):
                old = self.manifest[key]
                self.manifest[key] = "bad"
                self.save_manifest()
                with self.assertRaisesRegex(ValueError, "任务、字体或图像"):
                    reflow.run_reflow(
                        self.job, self.joint, self.pred, self.root / ("out-" + key), rime=self.rime
                    )
                self.manifest[key] = old
        self.manifest["mode"] = "mean"
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "point"):
            reflow.run_reflow(self.job, self.joint, self.pred, self.root / "mode", rime=self.rime)
        self.manifest["mode"] = "point"
        self.save_manifest()
        self.pred.write_text(json.dumps({"wrong": ""}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "行号"):
            reflow.run_reflow(self.job, self.joint, self.pred, self.root / "ids", rime=self.rime)
        self.pred.write_text(json.dumps({"s": "A"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "字数"):
            reflow.run_reflow(self.job, self.joint, self.pred, self.root / "length", rime=self.rime)
        self.pred.write_text(json.dumps({"s": ""}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "词典"):
            reflow.run_reflow(self.job, self.joint, self.pred, self.root / "resources")

    def test_initial_proposal_passes_original_other_row_and_records_audit(self):
        self.manifest["lines"] = [
            {"id": "x", "count": 3, "candidates": [{"offset": 0, "spaced": []}]},
            {"id": "y", "count": 3, "candidates": [{"offset": 0, "spaced": []}]},
        ]
        self.save_manifest()
        self.pred.write_text(
            json.dumps({"x": "aXc", "y": "甲乙丙"}, ensure_ascii=False), encoding="utf-8"
        )

        def fake(image, row, grid, font, index, base, proposals, half):
            records = [dict(p, measurement={"score": 0}, delta=0, ink_delta=0) for p in proposals]
            return {"score": 0}, records

        out = self.root / "reordered"
        with mock.patch.object(reflow, "measure_alternatives", side_effect=fake):
            result = reflow.run_reflow(self.job, self.joint, self.pred, out, rime=self.rime)
        self.assertEqual(result, {"x": "aBc", "y": "甲乙丙"})
        audit = json.loads((out / "audit.json").read_text())
        self.assertEqual(audit["lines"][0]["proposals"][0]["phrase"], "甲乙丙")
        self.assertEqual(audit["lines"][0]["proposals"][0]["kind"], "initials")
        self.assertEqual(audit["lines"][0]["reason"], "accepted")
        self.assertEqual(audit["lines"][1]["reason"], "no_scored_proposal")


if __name__ == "__main__":
    unittest.main()
