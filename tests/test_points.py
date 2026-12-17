import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaiclab.points import match_points


class FakeFace:
    def __init__(self, path, index=0):
        self.path, self.index = path, index

    def set_pixel_sizes(self, width, height):
        pass

    def get_char_index(self, code):
        return code if chr(code) in "AB" else 0

    def load_char(self, char, flags):
        colors = {"A": [255, 128, 255, 128], "B": [128, 255, 128, 255]}
        bitmap = types.SimpleNamespace(rows=2, width=2, pitch=2, buffer=colors[char])
        self.glyph = types.SimpleNamespace(bitmap_left=0, bitmap_top=2, bitmap=bitmap)


class PointTests(unittest.TestCase):
    def setUp(self):
        self.fake_ft = types.SimpleNamespace(Face=FakeFace, FT_LOAD_RENDER=4, FT_LOAD_NO_HINTING=2)
        self.patch = patch.dict("sys.modules", {"freetype": self.fake_ft})
        self.patch.start()
        self.addCleanup(self.patch.stop)
        tmp = tempfile.NamedTemporaryFile()
        self.addCleanup(tmp.close)
        self.font = tmp.name
        a = np.full((10, 10, 3), 255, dtype=np.uint8)
        a[1:3, 1:3] = 0
        a[1:3, 5:7] = 127
        self.image = Image.fromarray(a)
        self.geometry = {
            "left": 10,
            "baseline": 10,
            "advance": 10,
            "sample_radius": 1,
            "points": [[10, 8, 2, 2], [20, 8, 6, 2]],
        }

    def run_match(self, geometry=None, chars="ABX"):
        return match_points(
            self.image,
            chars=chars,
            font=self.font,
            size=12,
            count=2,
            sampling=geometry or self.geometry,
        )

    def test_exact_sample_and_unsupported_font_glyph(self):
        actual = self.run_match()
        np.testing.assert_array_equal(actual[:, :2], [[0, 127], [127, 0]])
        self.assertTrue(np.isinf(actual[:, 2]).all())

    def test_hint_union(self):
        self.fake_ft.FT_LOAD_TARGET_LIGHT = 16
        with patch.object(
            FakeFace, "load_char", autospec=True, side_effect=FakeFace.load_char
        ) as draw:
            actual = self.run_match(dict(self.geometry, hints=["none", "light", "normal"]))
        self.assertEqual({call.args[2] for call in draw.call_args_list}, {6, 20, 4})
        np.testing.assert_array_equal(actual[:, :2], [[0, 127], [127, 0]])
        for value in [[], ["none", "none"], ["bad"], "light"]:
            with self.assertRaises(ValueError):
                self.run_match(dict(self.geometry, hints=value))

    def test_reject_shared_points(self):
        geometry = dict(self.geometry, advance=1, points=[[11, 8, 2, 2]])
        with self.assertRaisesRegex(ValueError, "multiple character positions"):
            self.run_match(geometry)

    def test_unobservable_position(self):
        geometry = dict(self.geometry, points=[[10, 8, 2, 2]])
        actual = self.run_match(geometry)
        self.assertTrue(np.isinf(actual[1]).all())

    def test_out_of_bounds_sample(self):
        geometry = dict(self.geometry, points=[[10, 8, 0, 0]])
        with self.assertRaisesRegex(ValueError, "outside"):
            self.run_match(geometry)

    def test_unexplained_ink(self):
        geometry = dict(self.geometry, points=[[2, 2, 2, 2]])
        with self.assertRaisesRegex(ValueError, "no candidate"):
            self.run_match(geometry)


if __name__ == "__main__":
    unittest.main()
