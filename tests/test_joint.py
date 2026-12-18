import importlib.util
import itertools
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from mosaiclab.demo import dejavu_font
from mosaiclab.joint import Layout, _prune, decode_line, run_joint
from mosaiclab.renderer import GlyphAtlas
from mosaiclab.substitute import replacements, run_substitute, select_path


class Joint(unittest.TestCase):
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
            beam=64,
            phases=1,
            category_weight=0,
            run_bonus=0,
            sigma=0.1,
            slack=1,
        )

    def canvas(self, text, start=1, space=None):
        arr = np.zeros((6, 18), dtype="f")
        pos = start
        for j, c in enumerate(text):
            if space == j:
                pos += 2
            i = self.bank.chars.index(c)
            arr[1:5, pos : pos + 4] += self.atlas.ink[i]
            pos += self.atlas.advances[i]
        return arr

    @staticmethod
    def blocks(raw, mode):
        if mode == "point":
            return raw[::3, ::3]
        return raw.reshape(2, 3, 6, 3).mean((1, 3))

    def read(self, text, layout=None, mode="mean", space=None):
        cells = self.blocks(self.canvas(text, space=space), mode)
        raw = np.rint(255 * cells.repeat(3, 0).repeat(3, 1)).astype("uint8")
        return decode_line(
            Image.fromarray(raw),
            (1, 1, 9, 5),
            3,
            3,
            [0, 0],
            mode,
            0,
            255,
            self.bank,
            layout or self.layout,
            k=64,
        )

    def test_joint_cost_matches_whole_canvas(self):
        # Two narrow glyphs can share a cell. Exhaustive enumeration on this
        # small alphabet verifies every retained path, not only its winner.
        for mode in ("point", "mean"):
            result = self.read("BBA", mode=mode)
            self.assertTrue(result)
            target = np.rint(255 * self.blocks(self.canvas("BBA"), mode)[:, :3]) / 255
            for cand in result:
                self.assertNotIn("C", cand["text"])
                predicted = self.blocks(self.canvas(cand["text"]), mode)
                diff = predicted.copy()
                diff[:, :3] -= target
                width = sum(4 if c == "A" else 2 for c in cand["text"])
                cost = (diff**2).sum() / (2 * 0.1**2) + ((width - 8) / 0.5) ** 2
                self.assertAlmostEqual(cand["cost"], cost, places=4)
            self.assertEqual(
                {c["text"] for c in result},
                {"".join(p) for p in itertools.product("AB", repeat=3)} - {"AAA"},
            )
        first = self.read("BBA")[0]
        self.assertEqual(first["text"], "BBA")
        self.assertEqual(first["x"], [1, 3, 5])

    def test_optional_gap_and_offsets(self):
        result = self.read("BBB", replace(self.layout, sigma=0.02, gap=2, offsets=(0, 1)), space=1)
        self.assertEqual(result[0]["text"], "BBB")
        self.assertEqual(result[0]["spaced"], [1])
        self.assertEqual(result[0]["x"], [1, 5, 7])
        self.assertEqual(len({item["text"] for item in result}), len(result))

    def test_margins_retaining_vertical_signal(self):
        a = self.read("BBA", replace(self.layout, border=0.99))
        self.assertEqual(a[0]["text"], "BBA")
        self.assertLess(a[0]["cost"], 0.002)

    def test_invalid_settings_and_no_path(self):
        for opts in [
            dict(sigma=0),
            dict(gap=-1),
            dict(beam=0),
            dict(offsets=()),
            dict(phases=1.5),
            dict(border=2),
            dict(width_sigma=-1),
        ]:
            with self.assertRaises(ValueError):
                replace(self.layout, **opts)
        self.assertFalse(self.read("BBA", replace(self.layout, advance=1, slack=0)))
        with self.assertRaises(ValueError):
            self.read("BBA", mode="unknown")

    def test_residual_keeps_neighbors_and_checks_width(self):
        bank = SimpleNamespace(
            chars="ABC",
            get=lambda *args: GlyphAtlas(
                np.stack([self.atlas.ink[0], self.atlas.ink[1], 1 - self.atlas.ink[0]]),
                np.array([4, 2, 4]),
                (0, 0),
                np.ones(3, dtype=bool),
            ),
        )
        cells = self.blocks(self.canvas("BBA"), "mean")
        raw = np.rint(255 * cells.repeat(3, 0).repeat(3, 1)).astype("uint8")
        path = dict(text="BBC", x=[1, 3, 5])
        costs = replacements(
            Image.fromarray(raw),
            (1, 1, 9, 5),
            {"step": 3, "origin": [0, 0]},
            "mean",
            0,
            255,
            bank,
            self.layout,
            path,
        )
        self.assertEqual(costs[2, 0], 0)
        self.assertGreater(costs[2, 2], 0)
        self.assertTrue(np.isinf(costs[2, 1]))
        self.assertTrue(np.isinf(costs[:2, 0]).all())

    def test_select_measured_layout(self):
        a, b = {"text": "字X"}, {"text": "句Y"}
        row = dict(id="m", candidates=[a, b])
        self.assertIs(select_path(row, "句Y"), b)
        with self.assertRaisesRegex(ValueError, "不在"):
            select_path(row, "句Z")
        with self.assertRaises(ValueError):
            select_path(row, None)
        row["symbols"] = [{"position": 1, "matches": [{"character": "★"}]}]
        self.assertIs(select_path(row, "句★"), b)
        self.assertIsNone(select_path(dict(id="m", candidates=[]), ""))

    def test_pruning_ties(self):
        scores = np.array([[1.0, 1.0, np.inf], [0.0, 1.0, 2.0]])
        rows, cols = _prune(scores, 3)
        self.assertEqual(list(zip(rows, cols)), [(1, 0), (0, 0), (0, 1)])
        self.assertIsNone(_prune(np.full((3, 2), np.inf), 4))

    @unittest.skipUnless(importlib.util.find_spec("freetype"), "requires FreeType")
    def test_end_to_end_no_transcript(self):
        font = dejavu_font()
        if font is None:
            self.skipTest("requires DejaVu Sans")
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            Image.new("L", (26, 26), 255).save(d / "image.png")
            job = dict(
                size=23,
                charset="X",
                font=str(font),
                image="image.png",
                mode="mean",
                grid=dict(step=5, origin=[0, 0]),
                joint=dict(size=23.25, phases=2),
                lines=[dict(id="s", box=[2, 2, 18, 25], count=1)],
            )
            (d / "job.json").write_text(json.dumps(job))
            best = run_joint(d / "job.json", d / "run")
            self.assertEqual(best, {"s": "X"})
            self.assertEqual(best, json.loads((d / "run/prediction.json").read_text()))
            data = json.loads((d / "run/joint.json").read_text())
            self.assertTrue(data["approximate"])
            self.assertEqual(data["lines"][0]["layout"]["size"], 23.25)
            self.assertNotIn("truth", data)
            run_substitute(d / "job.json", d / "run/joint.json", d / "swap")
            summary = json.loads((d / "swap/substitutions.json").read_text())
            self.assertEqual(summary["lines"][0]["slots"][0]["chars"], "X")
            (d / "job.json").write_text(json.dumps({**job, "size": 24}))
            with self.assertRaisesRegex(ValueError, "不一致"):
                run_substitute(d / "job.json", d / "run/joint.json", d / "swap2")
            with self.assertRaises(ValueError):
                run_joint(d / "job.json", d / "run")


if __name__ == "__main__":
    unittest.main()
