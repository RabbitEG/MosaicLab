import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mosaiclab.match import match

FONT = Path("/usr/share/fonts/dejavu/DejaVuSans.ttf")


def source():
    font = ImageFont.truetype(str(FONT), 32)
    canvas = Image.new("RGB", (64, 64), (255, 255, 255))
    ImageDraw.Draw(canvas).text(
        (7, 9 + round(32 * 0.86)), "A", font=font, anchor="ls", fill=(0, 0, 0)
    )
    return canvas


def mosaic(image, step, origin, point):
    pixels = np.array(image)
    out = pixels.copy()
    ox, oy = origin
    for y in range(oy - ((oy + step - 1) // step) * step, pixels.shape[0], step):
        for x in range(ox - ((ox + step - 1) // step) * step, pixels.shape[1], step):
            left, top, right, bottom = (
                max(0, x),
                max(0, y),
                min(x + step, pixels.shape[1]),
                min(y + step, pixels.shape[0]),
            )
            if left >= right or top >= bottom:
                continue
            out[top:bottom, left:right] = (
                pixels[top, left]
                if point
                else np.rint(pixels[top:bottom, left:right].mean((0, 1))).astype("uint8")
            )
    return Image.fromarray(out)


@unittest.skipUnless(FONT.exists(), "DejaVu Sans is needed for these synthetic tests")
class MatchTest(unittest.TestCase):
    def arguments(self, mode="mean"):
        return dict(
            box=(7, 9, 39, 41),
            count=1,
            chars="AX\U0010ffff",
            font=str(FONT),
            size=32,
            step=4,
            origin=(3, 1),
            mode=mode,
            bg=255,
            fg=0,
            shift=0,
        )

    def test_synthetic_character_for_both_pixel_modes(self):
        for mode in ("mean", "point"):
            with self.subTest(mode=mode):
                observed = mosaic(source(), 4, (3, 1), mode == "point")
                result = match(observed, **self.arguments(mode))
                self.assertEqual(result.shape, (1, 3))
                self.assertLess(result[0, 0], result[0, 1])
                self.assertTrue(np.isinf(result[0, 2]))
                self.assertTrue(np.all(result[0, :2] >= 0))

    def test_grid_origin_normalized(self):
        observed = mosaic(source(), 4, (3, 1), True)
        kwargs = self.arguments("point")
        first = match(observed, **kwargs)
        kwargs["origin"] = (3 + 8, 1 - 12)
        np.testing.assert_equal(first, match(observed, **kwargs))

    def test_empty_sampling_is_not_reported_as_perfect_match(self):
        kwargs = dict(
            box=(0, 0, 4, 4),
            count=5,
            chars="AB",
            font=str(FONT),
            size=8,
            step=40,
            origin=(0, 0),
            mode="point",
            bg=255,
            fg=0,
            shift=0,
        )
        result = match(Image.new("RGB", (4, 4), "white"), **kwargs)
        self.assertTrue(np.isinf(result[-1]).all())

    def test_invalid_inputs(self):
        kwargs = self.arguments()
        kwargs["step"] = 0
        with self.assertRaises(ValueError):
            match(source(), **kwargs)
        kwargs = self.arguments()
        kwargs["fg"] = kwargs["bg"]
        with self.assertRaises(ValueError):
            match(source(), **kwargs)
        kwargs = self.arguments()
        kwargs["box"] = (-1, 0, 20, 20)
        with self.assertRaises(ValueError):
            match(source(), **kwargs)
        kwargs = self.arguments()
        kwargs["mode"] = "guess"
        with self.assertRaises(ValueError):
            match(source(), **kwargs)


if __name__ == "__main__":
    unittest.main()
