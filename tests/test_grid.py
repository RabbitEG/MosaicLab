import io
import json
import unittest

import numpy as np
from PIL import Image

from mosaiclab.grid import estimate_grid


def mosaic(step, origin=(0, 0), size=(400, 240)):
    width, height = size
    generator = np.random.default_rng(472)
    pattern = generator.integers(5, 250, (height // step + 3, width // step + 3, 3), dtype=np.uint8)
    x = (np.arange(width) - origin[0]) // step + 1
    y = (np.arange(height) - origin[1]) // step + 1
    return Image.fromarray(pattern[y[:, None], x[None, :]])


class GridTests(unittest.TestCase):
    def test_integer_grids_and_global_origin_in_crops(self):
        for step in (5, 6, 9, 13, 21):
            image = mosaic(step, origin=(2, 3))
            with self.subTest(step=step):
                result = estimate_grid(image, [(21, 19, 361, 211)])
                self.assertEqual(result["step"], step)
                self.assertEqual(result["origin"], [2, 3])
                self.assertGreaterEqual(result["confidence"], 0)
                self.assertLessEqual(result["confidence"], 1)
                json.dumps(result)

    def test_weak_alternating_edges_are_not_skipped(self):
        # Most contrast is at 16 px, but tiny real block edges occur every 8 px.
        cells = np.tile(np.array([0, 3, 100, 97], dtype=np.uint8), 5)
        image = Image.fromarray((cells[:, None] + cells[None, :]).repeat(8, 0).repeat(8, 1))
        self.assertEqual(estimate_grid(image)["step"], 8)

    def test_jpeg_compression(self):
        image = mosaic(13, origin=(2, 3))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=70)
        buffer.seek(0)
        result = estimate_grid(Image.open(buffer), [(15, 19, 380, 220)])
        self.assertEqual((result["step"], result["origin"]), (13, [2, 3]))

    def test_fractional_grid_after_resizing(self):
        image = mosaic(20, size=(800, 800)).resize((776, 776), Image.Resampling.BILINEAR)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        result = estimate_grid(Image.open(buffer), [(20, 20, 750, 750)])
        self.assertIn("fractional_alternative", result)
        self.assertAlmostEqual(result["fractional_alternative"]["step"], 19.4, delta=0.1)
        self.assertTrue(any("noninteger" in warning for warning in result["warnings"]))

    def test_rejects_constant_image_and_bad_boxes(self):
        image = Image.new("RGB", (100, 100), "white")
        with self.assertRaises(ValueError):
            estimate_grid(image)
        with self.assertRaises(ValueError):
            estimate_grid(image, [(10, 10, 200, 90)])
        with self.assertRaises(ValueError):
            estimate_grid(image, [])
        with self.assertRaises(ValueError):
            estimate_grid(image, [(10, 10, 20.5, 90)])
        with self.assertRaises(ValueError):
            estimate_grid(image, min_step=8, max_step=7)

    def test_full_frame_is_reported_as_less_controlled(self):
        result = estimate_grid(mosaic(10))
        self.assertTrue(any("No regions" in warning for warning in result["warnings"]))


if __name__ == "__main__":
    unittest.main()
