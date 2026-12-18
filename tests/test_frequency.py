import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from PIL import Image

from mosaiclab.joint import Layout, decode_line
from mosaiclab.renderer import GlyphAtlas
from mosaiclab.search import BigramLM


class FrequencyTests(unittest.TestCase):
    def test_only_less_common_han_receive_a_penalty(self):
        lm = BigramLM("甲乙丙ABC1，", ["乙" * 10000, "丙" * 10])
        self.assertEqual(lm.rarity()[0], 8.0)
        self.assertGreater(lm.rarity()[2], 0)
        self.assertLess(lm.rarity()[2], 8)
        np.testing.assert_array_equal(lm.rarity()[[1, 3, 4, 5, 6, 7]], 0)
        np.testing.assert_array_equal(BigramLM("1a", ["1"]).rarity(), 0)
        np.testing.assert_array_equal(BigramLM("甲乙", []).rarity(), 0)

    def test_tied_glyphs_and_independent_language_weight(self):
        atlas = GlyphAtlas(
            np.ones((2, 4, 4), dtype="f"),
            np.array([4, 4]),
            (0, 0),
            np.ones(2, dtype=bool),
        )
        bank = SimpleNamespace(chars="甲乙", get=lambda *args: atlas)
        lm = BigramLM(bank.chars, ["乙" * 100])
        layout = Layout(4, 4, 0, phases=1, lm_weight=0)
        image = Image.new("L", (4, 4), color=0)
        args = (image, (0, 0, 4, 4), 1, 2, [0, 0], "point", 255, 0, bank)
        enabled = replace(layout, frequency_weight=0.35)
        for engine in [None, {}]:
            with self.subTest(width_first=engine):
                self.assertEqual(
                    decode_line(*args, layout, lm, width_first=engine)[0]["text"], "甲"
                )
                self.assertEqual(
                    decode_line(*args, enabled, lm, width_first=engine)[0]["text"], "乙"
                )
                with self.assertRaisesRegex(ValueError, "frequency_weight"):
                    decode_line(*args, enabled, width_first=engine)
        for value in [-0.1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                replace(layout, frequency_weight=value)
