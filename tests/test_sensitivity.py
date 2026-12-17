import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaiclab.cli import main
from mosaiclab.joint import Layout, _observations, _Projection
from mosaiclab.renderer import GlyphAtlas
from mosaiclab.substitute import replacements, run_substitute
from mosaiclab.workflow import digest


def fixture():
    pattern = np.array(
        [[0.2, 0.4, 0.8, 0.3], [0.8, 0.2, 0.5, 0.7], [0.3, 0.8, 0.4, 0.6], [0.7, 0.3, 0.8, 0.2]],
        dtype=np.float32,
    )
    atlas = GlyphAtlas(
        np.stack([pattern * 0.4, pattern * 0.9]),
        np.array([4, 4]),
        (0, 0),
        np.array([True, True]),
    )
    bank = SimpleNamespace(chars="AB", get=lambda *args: atlas)
    layout = Layout(size=4, advance=4, baseline=0, phases=1, sigma=0.1)
    img = Image.fromarray(np.rint(np.tile(pattern * 0.65, (1, 2)) * 255).astype("uint8"))
    path = dict(text="AA", x=[0, 4], spaced=[])
    return bank, layout, img, path


def whole_line_costs(image, bank, layout, path, mode, factor):
    """Brute-force absolute line scores, independent of substitution deltas."""
    obs, x0, ys = _observations(image, (0, 0, 8, 4), 2, [0, 0], 0, 255)
    proj = _Projection(bank, layout, obs, ys, 2, mode)
    try:
        result = []
        for pos in range(len(path["text"])):
            scores = []
            for candidate in bank.chars:
                proposed = list(path["text"])
                proposed[pos] = candidate
                predicted = np.zeros_like(proj.obs)
                for character, x in zip(proposed, path["x"]):
                    tick = round((x - x0) * layout.phases)
                    col, phase = divmod(tick, proj.period)
                    start = proj.pad + col
                    predicted[start : start + proj.cols] += proj.project(phase)[
                        bank.chars.index(character)
                    ]
                residual = proj.obs - factor * predicted
                for edge in proj.edges:
                    column = residual[proj.pad + edge]
                    column -= proj.shrink * column.mean()
                scores.append(float(np.square(residual).sum()))
            scores = np.array(scores)
            result.append((scores - scores.min()) / (2 * layout.sigma**2))
        return np.array(result)
    finally:
        proj.clear()


class GainSweepTests(unittest.TestCase):
    def test_sweep_matches_direct_gain_for_point_mean_and_edges(self):
        bank, layout, image, path = fixture()
        factors = (0.7, 1.0, 1.3)
        changed = False
        for mode in ("point", "mean"):
            for border in (0.0, 0.9):
                with self.subTest(mode=mode, border=border):
                    current = replace(layout, border=border)
                    sweep = {factor: [] for factor in factors}
                    args = (image, (0, 0, 8, 4), {"step": 2, "origin": [0, 0]}, mode, 0, 255, bank)
                    baseline = replacements(*args, current, path, gain_sweep=sweep)
                    np.testing.assert_allclose(baseline, replacements(*args, current, path))
                    for factor in factors:
                        direct = replacements(
                            *args, replace(current, gain=current.gain * factor), path
                        )
                        numeric = whole_line_costs(image, bank, current, path, mode, factor)
                        np.testing.assert_allclose(direct, numeric, atol=2e-5, rtol=2e-5)
                        expected = [
                            "".join(bank.chars[i] for i in np.flatnonzero(row == 0))
                            for row in direct
                        ]
                        self.assertEqual(sweep[factor], expected)
                    changed |= sweep[factors[0]] != sweep[factors[-1]]
        self.assertTrue(changed, "fixture must exercise a gain-dependent winner")


class SubstituteOptionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bank, self.layout, image, self.path = fixture()
        image.save(self.root / "image.png")
        (self.root / "font.dat").write_bytes(b"fixture")
        self.job = self.root / "job.json"
        self.job.write_text(json.dumps({"image": "image.png", "font": "font.dat"}))
        second = dict(text="BB", x=[0, 4], spaced=[])
        self.joint = self.root / "joint.json"
        self.joint.write_text(
            json.dumps(
                {
                    "input_sha256": digest(self.root / "image.png"),
                    "font_sha256": digest(self.root / "font.dat"),
                    "job_sha256": digest(self.job),
                    "font_index": 0,
                    "charset": "AB",
                    "mode": "point",
                    "grid": {"step": 2, "origin": [0, 0]},
                    "lines": [
                        {
                            "id": "line",
                            "box": [0, 0, 8, 4],
                            "bg": 0,
                            "fg": 255,
                            "layout": asdict(self.layout),
                            "candidates": [self.path, second],
                            "symbols": [],
                        }
                    ],
                }
            )
        )
        self.prediction = self.root / "prediction.json"
        self.prediction.write_text(json.dumps({"line": "BB"}))
        patcher = patch("mosaiclab.substitute.FontBank", return_value=self.bank)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cli_prediction_and_sensitivity_use_selected_path(self):
        out = self.root / "out"
        main(
            [
                "substitute",
                str(self.job),
                str(self.joint),
                "--prediction",
                str(self.prediction),
                "--sensitivity",
                "0.3",
                "--out",
                str(out),
            ]
        )
        data = json.loads((out / "substitutions.json").read_text())
        self.assertEqual(data["prediction_sha256"], digest(self.prediction))
        self.assertEqual(data["sensitivity"], 0.3)
        row = data["lines"][0]
        self.assertEqual((row["text"], row["layout_text"], row["joint_rank"]), ("BB", "BB", 2))
        self.assertEqual(len(row["slots"]), 2)
        with np.load(out / "deltas.npz") as matrices:
            expected = replacements(
                Image.open(self.root / "image.png"),
                (0, 0, 8, 4),
                {"step": 2, "origin": [0, 0]},
                "point",
                0,
                255,
                self.bank,
                self.layout,
                dict(text="BB", x=[0, 4], spaced=[]),
            )
            np.testing.assert_allclose(matrices[row["array"]], expected)
            for slot, losses in zip(row["slots"], expected):
                winners = slot["gain_winners"]
                self.assertEqual(len(winners), 3)
                self.assertEqual(
                    winners[1], "".join(self.bank.chars[i] for i in np.flatnonzero(losses == 0))
                )
                self.assertEqual(slot["rank_changed"], len(set(winners)) > 1)
                self.assertEqual(slot["tied"], any(len(s) > 1 for s in winners))

    def test_prediction_symbol_reuses_measured_layout_without_sweep(self):
        joint = json.loads(self.joint.read_text())
        joint["lines"][0]["symbols"] = [{"position": 1, "matches": [{"character": "★"}]}]
        joint["lines"].append({"id": "empty", "candidates": []})
        self.joint.write_text(json.dumps(joint))
        self.prediction.write_text(json.dumps({"line": "B★", "empty": ""}))
        out = self.root / "symbol"
        run_substitute(self.job, self.joint, out, prediction=self.prediction)
        data = json.loads((out / "substitutions.json").read_text())
        row, empty = data["lines"]
        self.assertEqual((row["text"], row["layout_text"], row["joint_rank"]), ("B★", "BB", 2))
        self.assertNotIn("gain_winners", row["slots"][0])
        self.assertEqual(empty, {"id": "empty", "slots": [], "text": ""})

    def test_invalid_prediction_and_sensitivity_rejected_before_output(self):
        for prediction in ({}, {"line": "AB"}, {"line": None}):
            with self.subTest(prediction=prediction):
                self.prediction.write_text(json.dumps(prediction))
                out = self.root / "bad"
                with self.assertRaises(ValueError):
                    run_substitute(self.job, self.joint, out, prediction=self.prediction)
                self.assertFalse(out.exists())
        for sensitivity in (-0.1, 1, float("nan")):
            with self.subTest(sensitivity=sensitivity):
                out = self.root / "bad"
                with self.assertRaises(ValueError):
                    run_substitute(self.job, self.joint, out, sensitivity=sensitivity)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
