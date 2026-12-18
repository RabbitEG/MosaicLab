import ctypes
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaiclab.bitmap import bitmap_pixels
from mosaiclab.renderer import render_freetype


class BitmapTests(unittest.TestCase):
    def test_fallback_padding_negative_pitch_and_empty(self):
        bmp = types.SimpleNamespace(rows=2, width=2, pitch=-3, buffer=[1, 2, 99, 3, 4, 88])
        np.testing.assert_array_equal(bitmap_pixels(bmp), [[3, 4], [1, 2]])
        bmp.pitch = 3
        np.testing.assert_array_equal(bitmap_pixels(bmp), [[1, 2], [3, 4]])
        bmp.buffer = [1]
        with self.assertRaises(ValueError):
            bitmap_pixels(bmp)
        bmp.rows = 0
        self.assertEqual(bitmap_pixels(bmp).shape, (0, 0))

    def test_real_glyphs_match_public_buffer_and_survive_reload(self):
        try:
            import freetype
        except ImportError:
            self.skipTest("freetype-py is unavailable")
        font = Path("/usr/share/fonts/dejavu/DejaVuSans.ttf")
        if not font.is_file():
            self.skipTest("DejaVu Sans is unavailable")
        face = freetype.Face(str(font))
        snapshots = []
        for size in (13, 31, 64):
            face.set_pixel_sizes(0, size)
            for flag in (
                freetype.FT_LOAD_RENDER,
                freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING,
            ):
                for char in "Ajg@ ":
                    face.load_char(char, flag)
                    bmp = face.glyph.bitmap
                    if not bmp.width or not bmp.rows:
                        continue
                    expected = np.asarray(bmp.buffer, dtype=np.uint8).reshape(bmp.rows, bmp.pitch)
                    expected = expected[:, : bmp.width].copy()
                    pixels = bitmap_pixels(bmp)
                    np.testing.assert_array_equal(pixels, expected)
                    snapshots.append((pixels, expected))
        for pixels, expected in snapshots:
            np.testing.assert_array_equal(pixels, expected)

        def reference(bmp):
            return np.asarray(bmp.buffer, dtype=np.uint8).reshape(bmp.rows, bmp.pitch)[
                :, : bmp.width
            ]

        actual = render_freetype(font, 31.5, "Ajg @", hint="light", phase=0.25)
        with patch("mosaiclab.renderer.bitmap_pixels", reference):
            baseline = render_freetype(font, 31.5, "Ajg @", hint="light", phase=0.25)
        np.testing.assert_array_equal(actual.ink, baseline.ink)
        np.testing.assert_array_equal(actual.advances, baseline.advances)
        self.assertEqual(actual.origin, baseline.origin)

    def test_negative_pitch_ctypes_copy(self):
        try:
            import freetype
        except ImportError:
            self.skipTest("freetype-py is unavailable")
        storage = (ctypes.c_ubyte * 6)(1, 2, 99, 3, 4, 88)
        raw = freetype.FT_Bitmap()
        raw.rows, raw.width, raw.pitch = 2, 2, -3
        raw.buffer = ctypes.cast(ctypes.byref(storage, 3), ctypes.POINTER(ctypes.c_ubyte))
        pixels = bitmap_pixels(freetype.Bitmap(raw))
        storage[3] = 0
        np.testing.assert_array_equal(pixels, [[3, 4], [1, 2]])
        raw.buffer = ctypes.POINTER(ctypes.c_ubyte)()
        with self.assertRaises(ValueError):
            bitmap_pixels(freetype.Bitmap(raw))
