import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import notice_local as refine


class Notice(unittest.TestCase):
    def test_tied_closing_punctuation(self):
        cols = {c: i for i, c in enumerate("甲【】。")}
        x = np.zeros((5, len(cols)))
        self.assertEqual(refine.close_title("【甲。", x[:3], cols), "【甲】")
        for text in ("", "【甲甲", "甲【甲。", "【甲】。", "【【甲。"):
            self.assertEqual(refine.close_title(text, x[: len(text)], cols), text)
        x[2, cols["】"]] = 0.01
        self.assertEqual(refine.close_title("【甲。", x[:3], cols), "【甲。")

    def test_calendar_and_unsupported_are_frozen(self):
        text = "2月甲（周五）丙甲乙"
        cols = {c: i for i, c in enumerate("月甲（周五）乙")}
        cost = np.zeros((len(text), len(cols)))
        cost[-1] = 20
        cost[-2, cols["甲"]] = np.inf
        self.assertEqual(refine.select_positions(text, cost, cols, list(cols.values())), [2])

    def test_empty_inputs_need_no_forward_pass(self):
        with patch.dict("sys.modules", {"torch": object()}):
            meta = {"lines": [{"id": "1"}], "charset": "甲"}
            for p in ({"1": ""}, {"1": "甲"}):
                self.assertEqual(refine.decode(None, {}, meta, p, {}, 1), (p, []))
