import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaiclab.joint import Layout, decode_line
from mosaiclab.renderer import GlyphAtlas
from mosaiclab.search import BigramLM
from mosaiclab.width_first import WidthOptions, _ownership, group_keys, transition_cost, width_paths


class WidthFirst(unittest.TestCase):
    def setUp(self):
        # Independent in-memory font with narrow digits and Latin glyphs.
        ink = np.array(
            [
                [[1, 0, 0, 1], [1, 1, 1, 1], [1, 0, 0, 1], [0, 0, 0, 0]],
                [[1, 1, 1, 1], [0, 1, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0]],
                [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]],
                [[1, 1, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]],
                [[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]],
                [[1, 0, 0, 1], [1, 1, 1, 1], [1, 0, 0, 1], [0, 0, 0, 0]],
            ],
            dtype=np.float32,
        )
        self.atlas = GlyphAtlas(
            ink,
            np.array([4, 4, 2, 2, 2, 4]),
            (0, 0),
            np.array([True, True, True, True, True, False]),
        )
        self.bank = SimpleNamespace(chars="甲乙12A丙", get=lambda *args: self.atlas)
        self.layout = Layout(
            size=4,
            advance=4,
            baseline=0,
            offsets=(0,),
            phases=1,
            beam=128,
            sigma=0.1,
            slack=1,
            progress=0,
        )

    def decode(self, text, *, layout=None, mode="point", lm=None, options=None, start=2):
        raw = np.zeros((6, 40), dtype=np.float32)
        x = start
        for ch in text:
            i = self.bank.chars.index(ch)
            raw[1:5, x : x + 4] += self.atlas.ink[i]
            x += int(self.atlas.advances[i])
        cells = raw[::2, ::2]
        pix = np.uint8(np.rint(cells.repeat(2, 0).repeat(2, 1) * 255))
        return decode_line(
            Image.fromarray(pix),
            (2, 1, x, 5),
            len(text),
            2,
            [0, 0],
            mode,
            0,
            255,
            self.bank,
            layout or self.layout,
            lm=lm,
            k=16,
            width_first={} if options is None else options,
        )

    def test_sample_ownership_half_open_and_fractional(self):
        # Phases are quarter-pixels, sample columns every 3 pixels.
        # Floor boundary at 3.75 assigns x=3 and x=6 to the next glyph.
        a = _ownership(1, 15, 12, 4, 4)
        b = _ownership(15, 28, 12, 4, 4)
        self.assertEqual(a.tolist(), [True, False, False, False])
        self.assertEqual(b.tolist(), [True, True, False, False])
        # Absolute x=3 appears as the second sample of a and first of b.
        # With floor boundaries it belongs solely to the latter.
        self.assertFalse(a[1])
        self.assertTrue(b[0])

    def test_group_categories_and_narrow_widths(self):
        proj = SimpleNamespace(
            text="甲12A丙",
            valid=np.array([True, True, True, True, False]),
            widths=np.array([4, 2, 3, 2, 4]),
            bank=SimpleNamespace(chars="甲12A丙"),
        )
        groups = group_keys(proj, True)
        self.assertEqual(groups[("C", 4.0)], [0])
        self.assertEqual(groups[("D", 2.0)], [1])
        self.assertEqual(groups[("D", 3.0)], [2])
        self.assertEqual(groups[("L", 2.0)], [3])
        self.assertNotIn(("L", 2.0), group_keys(proj, False))
        self.assertTrue(np.isinf(transition_cost("S", "C")))

    def test_optional_symbols_and_automatic_schedule_fallback(self):
        text = "甲A.,?!/@“”…”"
        proj = SimpleNamespace(
            text=text,
            valid=np.ones(len(text), dtype=bool),
            widths=np.full(len(text), 2.0),
            bank=SimpleNamespace(chars=text),
        )
        groups = group_keys(proj, True, True)
        self.assertEqual(groups[("P", 2.0)], list(range(2, len(text))))
        self.assertTrue(np.isfinite(transition_cost("L", ":", symbols=True)))
        with patch("mosaiclab.schedule.schedule_paths", return_value=[]):
            guesses = self.decode(
                "甲A", options={"schedule": True, "latin": False, "fallback_latin": True}
            )
        self.assertIn("甲A", [c["text"] for c in guesses])
        self.bank.chars = self.bank.chars.replace("A", "@")
        guesses = self.decode("甲@", options={"symbols": True})
        self.assertIn("甲@", [c["text"] for c in guesses])
        for opt in ("symbols", "fallback_latin"):
            with self.assertRaises(ValueError):
                WidthOptions(**{opt: 1})

    def test_digits_and_mixed_are_recovered(self):
        for text in ["甲1", "甲12", "甲A", "1甲"]:
            with self.subTest(text=text):
                result = self.decode(text)
                self.assertTrue(result)
                self.assertTrue(all("丙" not in r["text"] for r in result))
                self.assertIn(text, [r["text"] for r in result])

    def test_letter_tail_preserves_short_runs_and_other_classes(self):
        for prev, cur in (("D", "D"), ("C", "L"), ("L", "L"), ("LL", "C"), ("S", "L")):
            self.assertEqual(transition_cost(prev, cur, 2.6), transition_cost(prev, cur))
        self.assertEqual(transition_cost("LL", "L", 2.6), 2.6)
        self.assertEqual(transition_cost("LL", "L"), 4.1)
        with self.assertRaises(ValueError):
            WidthOptions(latin_tail=float("nan"))
        before = self.decode("甲AA")
        after = self.decode("甲AA", options={"latin_tail": 2.6})
        self.assertEqual(before[0], after[0])
        self.assertTrue(self.decode("甲AAA", options={"latin_tail": 2.6}))

    def test_offsets_and_optional_bigram(self):
        lm = BigramLM(self.bank.chars, ["甲乙"] * 30)
        layout = replace(self.layout, offsets=(0, 1), lm_weight=0.5)
        result = self.decode("甲乙", layout=layout, lm=lm)
        self.assertTrue(result)
        self.assertIn("甲乙", [r["text"] for r in result])
        self.assertTrue(all(r["offset"] in (0, 1) for r in result))

    def test_bigram_changes_choice_when_glyphs_tie(self):
        ink = self.atlas.ink.copy()
        ink[1] = ink[0]
        atlas = GlyphAtlas(ink, self.atlas.advances, self.atlas.origin, self.atlas.supported)
        self.bank = SimpleNamespace(chars=self.bank.chars, get=lambda *args: atlas)
        layout = replace(self.layout, lm_weight=5)
        for preferred in ("甲甲", "乙乙"):
            lm = BigramLM(self.bank.chars, [preferred] * 10000)
            result = self.decode("甲甲", layout=layout, lm=lm)
            self.assertEqual(result[0]["text"], preferred)

    def test_each_start_offset_is_scored(self):
        projection = SimpleNamespace(mode="point", cfg=SimpleNamespace(offsets=(0, 1, -1)))

        class Cache:
            def cache_clear(self):
                self.cleared = True

        class Engine:
            def __init__(self):
                self.calls = []
                self.local = Cache()

            def paths(self, start, end, count):
                self.calls.append((start, end, count))
                return [(1.0, 0, "C", ("path",))]

            def recover(self, path):
                return [("甲", 0, False)]

        engine = Engine()
        with patch("mosaiclab.width_first.WidthSearch", return_value=engine):
            pool = width_paths(projection, WidthOptions(offset_penalty=2), 5, 10, 1, None, 1)
        self.assertEqual(engine.calls, [(5, 10, 1), (6, 10, 1), (4, 10, 1)])
        self.assertEqual([row[0] for row in pool], [1, 3, 3])
        self.assertTrue(engine.local.cleared)

    def test_invalid_options_empty_and_mean(self):
        for opts in [
            dict(latin=1),
            dict(half_end="yes"),
            dict(offset_penalty=-1),
            dict(retain=float("inf")),
            dict(column_cap=0),
            dict(column_cap=101),
        ]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                WidthOptions(**opts)
        with self.assertRaisesRegex(ValueError, "point"):
            self.decode("甲1", mode="mean")
        with self.assertRaisesRegex(ValueError, "配置对象"):
            self.decode("甲1", options=[])
        no_chars = SimpleNamespace(
            chars="丙",
            get=lambda *args: GlyphAtlas(
                self.atlas.ink[-1:], np.array([4]), (0, 0), np.array([False])
            ),
        )
        image = Image.new("L", (12, 6), 0)
        self.assertEqual(
            decode_line(
                image,
                (2, 1, 6, 5),
                1,
                2,
                [0, 0],
                "point",
                0,
                255,
                no_chars,
                self.layout,
                width_first={},
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
