import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaiclab.date_consistency import check_dates, refine_dates
from mosaiclab.workflow import digest, read_json, write_json

CHARS = "0123456789一二三四五六日天"


def matrices(texts):
    result = {}
    for key, text in texts.items():
        a = np.full((len(text), len(CHARS)), np.inf)
        for i, char in enumerate(text):
            if char in CHARS:
                a[i, CHARS.index(char)] = 0
        result[key] = a
    return result


def alternative(arr, pos, char, cost):
    arr[pos, CHARS.index(char)] = cost


class DateConsistencyTests(unittest.TestCase):
    def test_range_and_supported_standalone_year(self):
        texts = {
            "a": "2032年2月9日-2032年2月11日、2033年5月7日-2032年5月8日",
            "b": "截止2031年1月",
        }
        costs = matrices(texts)
        bad_end = texts["a"].rindex("2032")
        alternative(costs["a"], bad_end + 3, "3", 0.2)
        alternative(costs["b"], texts["b"].index("2031") + 3, "2", 0.2)
        out, audit = refine_dates(texts, costs, CHARS)
        self.assertEqual(out["a"][bad_end : bad_end + 4], "2033")
        self.assertEqual(out["b"], "截止2032年1月")
        self.assertEqual(audit["supported_year"], 2032)
        self.assertEqual(len(audit["changes"]), 2)
        json.dumps(audit, ensure_ascii=False)
        self.assertEqual(list(out), list(texts))
        self.assertTrue(all(len(out[k]) == len(texts[k]) for k in texts))

    def test_three_mentions_and_unverified_month(self):
        texts = {"t": "2月2日、3日、4日"}
        output, audit = refine_dates(texts, matrices(texts), CHARS)
        self.assertEqual(output, texts)
        self.assertFalse(audit["changes"])

    def test_weekday_and_adjacent_short_date(self):
        # 2032-12-16 and 17 are consecutive Thursday and Friday.
        texts = {"support": "2032年和2032年", "a": "12月16日（周一）、17日（周五）"}
        costs = matrices(texts)
        alternative(costs["a"], texts["a"].index("一"), "四", 0.1)
        out, audit = refine_dates(texts, costs, CHARS)
        self.assertEqual(out["a"], "12月16日（周四）、17日（周五）")
        self.assertEqual(len(audit["changes"]), 1)

    def test_weekday_can_select_visual_compatible_day(self):
        texts = {"support": "2032年、2032年", "a": "12月15日（周四）"}
        costs = matrices(texts)
        alternative(costs["a"], texts["a"].index("5日"), "6", 0.3)
        out, _ = refine_dates(texts, costs, CHARS)
        self.assertEqual(out["a"], "12月16日（周四）")

    def test_repeated_pair_can_resolve_visually_ambiguous_dates(self):
        texts = {
            "support": "2032年、2032年",
            "a": "12月16、17日",
            "b": "12月15日（周三）、17日（周五）",
        }
        costs = matrices(texts)
        alternative(costs["b"], texts["b"].index("5日"), "6", 0.1)
        alternative(costs["b"], texts["b"].index("三"), "四", 0.1)
        out, _ = refine_dates(texts, costs, CHARS)
        self.assertEqual(out["b"], "12月16日（周四）、17日（周五）")

    def test_high_cost_invalid_weekday_and_unavailable_year_do_not_force(self):
        texts = {"support": "2032年、2032年", "a": "12月15日（周四）", "b": "2031年"}
        costs = matrices(texts)
        alternative(costs["a"], texts["a"].index("5日"), "6", 2.1)
        alternative(costs["b"], 3, "2", 1.0)
        out, _ = refine_dates(texts, costs, CHARS)
        self.assertEqual(out, texts)

    def test_leading_zero_and_fixed_length(self):
        texts = {"support": "2032年、2032年", "a": "02月28日（周日）"}
        costs = matrices(texts)
        alternative(costs["a"], texts["a"].index("8日"), "9", 0.1)
        # A leap year is valid and matches this weekday.
        out, _ = refine_dates(texts, costs, CHARS)
        self.assertEqual(out["a"], "02月29日（周日）")

    def test_no_invented_constraints_or_unsupported_year(self):
        texts = {"a": "11月19日", "b": "2032年、2033年"}
        costs = matrices(texts)
        alternative(costs["a"], texts["a"].index("9日"), "8", 0)
        alternative(costs["b"], 3, "3", 0)
        out, audit = refine_dates(texts, costs, CHARS)
        self.assertEqual(out, texts)
        self.assertIsNone(audit["supported_year"])

    def test_input_validation_and_infinite_alternatives(self):
        texts = {"a": "1月1日"}
        costs = matrices(texts)
        with self.assertRaises(ValueError):
            refine_dates(texts, {}, CHARS)
        with self.assertRaises(ValueError):
            refine_dates(texts, {"a": costs["a"][:, :-1]}, CHARS)
        with self.assertRaises(ValueError):
            refine_dates(texts, {"a": np.full_like(costs["a"], np.nan)}, CHARS)
        with self.assertRaises(ValueError):
            refine_dates(texts, costs, CHARS + "0")
        self.assertEqual(refine_dates(texts, costs, CHARS)[0], texts)


if __name__ == "__main__":
    unittest.main()


class DateFiles(unittest.TestCase):
    def test_calendar_must_reuse_frozen_table(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pred = root / "initial.json"
            texts = {"first": "2032年、2032年", "second": "2031年"}
            costs = matrices(texts)
            alternative(costs["second"], 3, "2", 0.1)
            write_json(pred, texts)
            lines = [dict(id=k, text=v, array=k) for k, v in texts.items()]
            meta = dict(prediction_sha256=digest(pred), charset=CHARS, lines=lines)
            write_json(root / "substitutions.json", meta)
            np.savez(root / "deltas.npz", **costs)
            check_dates(root, pred, root / "out")
            self.assertEqual(read_json(root / "out/prediction.json")["second"], "2032年")
            self.assertEqual(read_json(root / "out/audit.json")["changes"][0]["position"], 4)
            write_json(pred, {**texts, "second": "2034年"})
            with self.assertRaisesRegex(ValueError, "原始预测"):
                check_dates(root, pred, root / "wrong")
            self.assertFalse((root / "wrong").exists())
