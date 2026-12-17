import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mosaiclab.renderer import render_glyphs


class RenderGlyphsTests(unittest.TestCase):
    def setUp(self):
        self.font = Path("/usr/share/fonts/dejavu/DejaVuSans.ttf")
        if not self.font.is_file():
            self.skipTest("DejaVu Sans is unavailable")

    def test_baseline_advance_and_bearings(self):
        atlas = render_glyphs(self.font, 32, "Ajg ", padding=4)
        face = ImageFont.truetype(str(self.font), 32)
        self.assertEqual(atlas.ink.shape[0], 4)
        self.assertEqual(atlas.ink.dtype, np.float32)
        np.testing.assert_allclose(atlas.advances, [face.getlength(ch) for ch in "Ajg "])
        self.assertTrue(atlas.supported.all())
        self.assertFalse(atlas.ink[3].any())
        for i, ch in enumerate("Ajg "):
            image = Image.new("L", (atlas.ink.shape[2], atlas.ink.shape[1]))
            ImageDraw.Draw(image).text(atlas.origin, ch, font=face, anchor="ls", fill=255)
            np.testing.assert_allclose(atlas.ink[i], np.asarray(image) / 255)
            self.assertFalse(atlas.ink[i, :4].any())
            self.assertFalse(atlas.ink[i, :, :4].any())
            self.assertFalse(atlas.ink[i, -4:].any())
            self.assertFalse(atlas.ink[i, :, -4:].any())

    def test_unsupported_is_excluded_and_duplicates_are_preserved(self):
        atlas = render_glyphs(self.font, 24, "A\U0010ffffA")
        np.testing.assert_array_equal(atlas.supported, [True, False, True])
        np.testing.assert_array_equal(atlas.ink[0], atlas.ink[2])
        self.assertFalse(atlas.ink[1].any())

    def test_bad_arguments(self):
        for size, chars, padding in [(0, "a", 0), (12, "", 0), (12, "a", -1)]:
            with self.assertRaises(ValueError):
                render_glyphs(self.font, size, chars, padding=padding)


class FreeTypeTests(unittest.TestCase):
    def test_fractional_position_and_size(self):
        try:
            import freetype  # noqa: F401

            from mosaiclab.renderer import render_freetype
        except ImportError:
            self.skipTest("freetype-py is unavailable")
        font = Path("/usr/share/fonts/dejavu/DejaVuSans.ttf")
        if not font.is_file():
            self.skipTest("DejaVu Sans is unavailable")
        a = render_freetype(font, 27.5, "Aj ", phase=0.0)
        b = render_freetype(font, 27.5, "Aj ", phase=0.5)
        self.assertTrue(a.supported.all())
        self.assertFalse(a.ink[2].any())
        self.assertEqual(a.advances[0], b.advances[0])
        self.assertFalse(np.array_equal(a.ink[0], b.ink[0]))


if __name__ == "__main__":
    unittest.main()
