import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase_raster as raster


class PhaseRasterTests(unittest.TestCase):
    def test_windows_are_averaged_and_shifted(self):
        def fake_atlas(face, chars, size, hint, xs, ys):
            self.assertEqual((size, hint), (40, "none"))
            ox, oy = xs[0] - 1, ys[0] - 1
            width, height = xs[1] + 2 - ox + 1, ys[1] + 2 - oy + 1
            values = (np.arange(height)[:, None] * 3 + np.arange(width)[None, :]) % 256
            return (
                np.broadcast_to(values, (len(chars), height, width)).astype("u1"),
                np.ones(len(chars), bool),
                ox,
                oy,
            )

        with mock.patch.object(raster, "atlas_for", fake_atlas):
            out = raster.render(None, "AB", 10, [0, 2], [0, -1])
        self.assertEqual(out.shape, (7, 11, 2, 2))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[0, 0, 0, 0]), 22)
        self.assertEqual(int(out[1, 0, 0, 0]) - int(out[0, 0, 0, 0]), 3)
        self.assertEqual(int(out[0, 1, 0, 0]) - int(out[0, 0, 0, 0]), 1)
        np.testing.assert_array_equal(out[:, :, :, 0], out[:, :, :, 1])

    def test_rejects_bad_inputs_and_excessive_allocations(self):
        for args in [
            ("A", 0, [0], [0]),
            ("A", 10, [0.5], [0]),
            ("A", 10, [0], []),
            ("A", 10, [0, 1000000], [0, 1000000]),
            ("", 10, [0], [0]),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                raster.render(None, *args)
        with mock.patch.object(raster, "_MAX_OUTPUT", 76):
            with self.assertRaisesRegex(ValueError, "256 MiB"):
                raster.render(None, "A", 10, [0], [0])

    def test_missing_character_is_error(self):
        with mock.patch.object(raster, "atlas_for", return_value=(None, np.array([False]), 0, 0)):
            with self.assertRaisesRegex(ValueError, "missing"):
                raster.render(None, "A", 10, [0], [0])


if __name__ == "__main__":
    unittest.main()
