import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from mosaiclab.emoji import find_color_spans, glyphs, match_emoji

FONT = Path("/usr/share/fonts/google-noto-emoji/NotoColorEmoji.ttf")
if not FONT.is_file():
    FONT = Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf")


@unittest.skipUnless(FONT.is_file(), "requires a colour emoji font")
class EmojiTests(unittest.TestCase):
    def test_synthetic_colour_mosaic(self):
        chars = "☀☁"
        face = glyphs(str(FONT), chars)
        image = Image.new("RGB", (40, 40), (47, 47, 48))
        candidate = face[0].resize((24, 24), Image.Resampling.LANCZOS)
        image.paste(candidate, (5, 5), candidate)
        arr = np.asarray(image).copy()
        for y in range(0, 40, 5):
            for x in range(0, 40, 5):
                arr[y : y + 5, x : x + 5] = np.rint(arr[y : y + 5, x : x + 5].mean((0, 1))).astype(
                    "uint8"
                )
        result = match_emoji(
            Image.fromarray(arr),
            region=(0, 0, 40, 40),
            grid_step=5,
            font=FONT,
            sizes=[(24, 24)],
            positions=[(5, 5)],
            characters=chars,
        )
        self.assertEqual(result[0]["character"], chars[0])
        self.assertLess(result[0]["error"], 1.0)

    def test_suggest_symbols_at_detected_position(self):
        from unittest.mock import patch

        from mosaiclab.emoji import suggest_symbols

        im = Image.new("RGB", (80, 80), (55, 55, 55))
        im.paste((255, 40, 20), (41, 22, 57, 36))
        with patch("mosaiclab.emoji.match_emoji", return_value=[dict(character="☀")]) as f:
            hit = suggest_symbols(
                im,
                box=[18, 18, 65, 42],
                candidate={"x": [18, 38]},
                size=20,
                step=4,
                font=FONT,
                bg=[55] * 3,
                mode="mean",
            )
            self.assertEqual(hit[0]["position"], 1)
            self.assertTrue(f.called)

    def test_point_sampling(self):
        chars = "☀☁"
        face = glyphs(str(FONT), chars)
        image = Image.new("RGB", (40, 40), (47, 47, 48))
        candidate = face[0].resize((24, 24), Image.Resampling.LANCZOS)
        image.paste(candidate, (5, 5), candidate)
        arr = np.asarray(image).copy()
        for y in range(0, 40, 5):
            for x in range(0, 40, 5):
                arr[y : y + 5, x : x + 5] = arr[y, x]
        result = match_emoji(
            Image.fromarray(arr),
            region=(0, 0, 40, 40),
            grid_step=5,
            font=FONT,
            sizes=[(24, 24)],
            positions=[(5, 5)],
            characters=chars,
            mode="point",
        )
        self.assertEqual(result[0]["character"], chars[0])
        self.assertLess(result[0]["error"], 1.0)

    def test_detects_colour_and_ignores_gray(self):
        a = np.full((20, 40, 3), 50, dtype=np.uint8)
        a[3:8, 6:10] = (200, 100, 40)
        a[4:9, 12:14] = (200, 100, 40)
        a[2:8, 25:30] = (220, 220, 220)
        image = Image.fromarray(a)
        self.assertEqual(
            find_color_spans(image, box=(0, 0, 40, 20)), [(6, 3, 10, 8), (12, 4, 14, 9)]
        )
        self.assertEqual(find_color_spans(image, box=(0, 0, 40, 20), gap=2), [(6, 3, 14, 9)])

    def test_invalid_region(self):
        with self.assertRaises(ValueError):
            match_emoji(
                Image.new("RGB", (30, 30)),
                region=(1, 0, 30, 30),
                grid_step=5,
                font=FONT,
                sizes=[(20, 20)],
                positions=[(5, 5)],
                characters="☀",
            )


if __name__ == "__main__":
    unittest.main()
