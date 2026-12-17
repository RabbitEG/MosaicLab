import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaiclab.joint import Layout, decode_line
from mosaiclab.renderer import GlyphAtlas
from mosaiclab.schedule import compile_fields, schedule_paths, vocabulary
from mosaiclab.width_first import WidthOptions


def make_font(chars):
    rng = np.random.default_rng(503)
    widths = np.array([3 if c == "1" else 4 if c in "0123456789:" else 6 for c in chars])
    ink = np.zeros((len(chars), 6, 6), dtype=np.float32)
    for i, width in enumerate(widths):
        ink[i, :, :width] = rng.integers(0, 2, size=(6, width))
    atlas = GlyphAtlas(ink, widths, (0, 0), np.ones(len(chars), dtype=bool))
    return SimpleNamespace(chars=chars, get=lambda *args: atlas), atlas


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.bank, self.atlas = make_font("甲年月日0123456789:")
        self.layout = Layout(
            size=6,
            advance=6,
            baseline=0,
            offsets=(0,),
            phases=1,
            beam=128,
            sigma=0.06,
            slack=1,
            progress=0,
        )

    def decode(self, text, *, enabled=True, bank=None, atlas=None):
        bank, atlas = bank or self.bank, atlas or self.atlas
        width = sum(int(atlas.advances[bank.chars.index(c)]) for c in text)
        pixels = np.zeros((6, width), dtype=np.uint8)
        x = 0
        for c in text:
            i = bank.chars.index(c)
            w = int(atlas.advances[i])
            pixels[:, x : x + w] = (atlas.ink[i, :, :w] * 255).astype(np.uint8)
            x += w
        return decode_line(
            Image.fromarray(pixels),
            (0, 0, width, 6),
            len(text),
            1,
            [0, 0],
            "point",
            0,
            255,
            bank,
            self.layout,
            k=8,
            width_first={
                "latin": False,
                "schedule": enabled,
                "field_sigma": 0.05,
                "field_prior": 0.2,
            },
        )

    def test_chinese_date_and_clock_through_decode_line(self):
        for text in ("甲2024年1月2日", "甲12:30"):
            with self.subTest(text=text):
                scheduled = []

                def probe(*args, **kwargs):
                    value = schedule_paths(*args, **kwargs)
                    scheduled.append(value)
                    return value

                with patch("mosaiclab.schedule.schedule_paths", side_effect=probe):
                    rows = self.decode(text)
                self.assertTrue(scheduled and scheduled[0])
                self.assertTrue(rows)
                self.assertIn(text, [row["text"] for row in rows])
                self.assertTrue(all(len(row["text"]) == len(text) for row in rows))

    def test_schedule_requires_latin_disabled(self):
        with self.assertRaisesRegex(ValueError, "latin"):
            WidthOptions(schedule=True, latin=True)
        with self.assertRaisesRegex(ValueError, "latin"):
            self.decode_invalid_options()

    def decode_invalid_options(self):
        image = Image.new("L", (6, 6))
        return decode_line(
            image,
            (0, 0, 6, 6),
            1,
            1,
            [0, 0],
            "point",
            0,
            255,
            self.bank,
            self.layout,
            width_first={"schedule": True, "latin": True},
        )

    def test_plain_and_missing_fields_fall_back(self):
        for text, chars in [("甲甲", "甲年月日0123456789:"), ("甲甲", "甲")]:
            with self.subTest(chars=chars):
                bank, atlas = make_font(chars)
                hits = []

                def probe(*args, **kwargs):
                    out = schedule_paths(*args, **kwargs)
                    hits.append(out)
                    return out

                with patch("mosaiclab.schedule.schedule_paths", side_effect=probe):
                    result = self.decode(text, bank=bank, atlas=atlas)
                self.assertEqual(hits, [[]])
                self.assertEqual(result, self.decode(text, enabled=False, bank=bank, atlas=atlas))
                self.assertEqual(result[0]["text"], text)

    def test_invalid_field_parameters_are_rejected(self):
        for option in (
            {"field_sigma": 0},
            {"field_sigma": float("nan")},
            {"field_cap": 0},
            {"field_cap": 101},
            {"field_prior": -1},
            {"field_prior": float("inf")},
            {"schedule": 1},
        ):
            with self.subTest(option=option), self.assertRaises(ValueError):
                WidthOptions(latin=False, **option)

    def test_fields_group_words_by_actual_glyph_advances(self):
        chars = "年月日0123456789:"
        widths = np.array([6 if c in "年月日" else 3 if c == "1" else 4 for c in chars])
        proj = SimpleNamespace(
            bank=SimpleNamespace(chars=chars), valid=np.ones(len(chars), dtype=bool), widths=widths
        )
        fields = compile_fields(proj)
        for field in fields:
            self.assertEqual(len(field.advances), len(field.words[0]) + 1)
            for word in field.words:
                observed = tuple(widths[chars.index(c)] for c in word)
                self.assertEqual(observed, tuple(np.diff(field.advances)))
        months = [f for f in fields if f.kind == "month"]
        self.assertTrue(any("11月" in f.words for f in months))
        self.assertTrue(any("12月" in f.words for f in months))
        eleven = next(f for f in months if "11月" in f.words)
        twelve = next(f for f in months if "12月" in f.words)
        self.assertIsNot(eleven, twelve)

    def test_vocabulary_has_valid_calendar_and_clock_fields(self):
        fields = {kind: words for kind, words, _ in vocabulary()}
        for kind, upper, marker in [("month", 12, "月"), ("date", 31, "日")]:
            values = [int(w[:-1]) for w in fields[kind] if w.endswith(marker)]
            self.assertEqual(values, list(range(1, upper + 1)))
        for kind in ("clock", "minute"):
            for word in fields[kind]:
                self.assertRegex(word, r"^\d{1,2}:\d{2}$")
                hour, minute = map(int, word.split(":"))
                self.assertTrue(0 <= hour < 24 and 0 <= minute < 60)
        self.assertIn("23:59", fields["minute"])
        self.assertNotIn("24:00", fields["minute"])
        self.assertNotIn("12:60", fields["minute"])
        self.assertTrue(all(re.fullmatch(r"\d{4}年", word) for word in fields["year"]))


if __name__ == "__main__":
    unittest.main()
