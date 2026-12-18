import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import point_phase
import span_review

from mosaiclab import span_repeat, spans
from mosaiclab.workflow import digest, read_json, write_json

CHARS = "甲乙丙丁戊己庚辛年月。"
VOCAB = {c: i for i, c in enumerate(["[UNK]", "[SEP]", "[CLS]", "[MASK]", *CHARS])}


def trial(i, old, new, *, mask=9.0, cost=0.0, floor=-1.0):
    return dict(
        i=i,
        old=old,
        new=new,
        masked=mask,
        cost=cost,
        floor=floor,
        count=sum(a != b for a, b in zip(old, new, strict=True)),
    )


class InputTests(unittest.TestCase):
    def test_only_use_the_selected_path(self):
        mats = np.array([[[0.0, 1.0]], [[30.0, 3.0]]])
        row = {
            "id": "a",
            "original": "甲",
            "selected": "乙",
            "path": 2,
            "candidates": [{"path": 2, "text": "乙"}],
        }

        def selected():
            return spans.selected_costs(
                {"a": "乙"}, {"lines": [row]}, {"lines": [{"id": "a"}]}, [mats]
            )

        result = selected()
        self.assertTrue(np.isinf(result[0][1][0, 0]))
        self.assertAlmostEqual(result[0][1][0, 1], 3 * math.log(2))
        self.assertEqual(mats[1, 0, 0], 30.0)
        for path in [0, 1, 3, True]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                row["path"] = path
                selected()
        row.update(path=2, candidates=[])
        with self.assertRaises(ValueError):
            selected()

    def test_phase_hash_and_shortlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "phase"
            point_phase.export(
                [{"id": "one"}],
                "甲乙",
                [np.array([[2.0, 0.0]])],
                np.zeros(2),
                1,
                folder,
                {"source": {"test": "hash"}},
            )
            source = {
                "inputs": {"test": "hash"},
                "phase": {n: digest(folder / n) for n in ["clues.json", "scores.npz"]},
            }
            write_json(root / "prediction.json", {"one": "乙"})
            source["prediction"] = digest(root / "prediction.json")
            write_json(root / "audit.json", source)
            mode, pred, chars, m, _ = spans.load_inputs(folder, root)
            self.assertEqual((mode, pred, chars), ("samples", {"one": "乙"}, "甲乙"))
            np.testing.assert_array_equal(m, [[np.inf, 0.0]])
            for name in ["clues.json", "scores.npz"]:
                bad = read_json(root / "audit.json")
                bad["phase"][name] = "not-the-measurement"
                write_json(root / "audit.json", bad)
                with self.assertRaisesRegex(ValueError, "hash"):
                    spans.load_inputs(folder, root)
                write_json(root / "audit.json", source)
            write_json(root / "prediction.json", {"one": "甲"})
            with self.assertRaisesRegex(ValueError, "hash"):
                spans.load_inputs(folder, root)

    def test_boundaries_unknowns_and_locked_fields(self):
        pred = {"x": "甲乙", "y": "丁甲2月丙乙"}
        m = np.zeros((8, len(CHARS)))
        m[6, 2] = np.inf
        b = spans.prepare(pred, CHARS, m, VOCAB, "point")
        np.testing.assert_array_equal(b["end"], [2, 2, 4, 4, 0, 0, 0, 8])
        self.assertEqual(b["seq"][2], VOCAB["[SEP]"])
        self.assertNotIn("。", b["alpha"])
        self.assertEqual(b["off"][2], 3)
        with self.assertRaises(ValueError):
            spans.prepare(pred, CHARS, m[:-1], VOCAB, "point")
        with self.assertRaises(ValueError):
            spans.prepare(pred, CHARS, m, VOCAB, "mean")

    def test_date_protection_is_local_to_one_line(self):
        pred = {"x": "甲2", "y": "月乙2月"}
        b = spans.prepare(pred, CHARS, np.zeros((6, len(CHARS))), VOCAB, "point")
        np.testing.assert_array_equal(b["end"], [1, 0, 4, 4, 0, 0])

    def test_language_inputs(self):
        self.assertEqual(span_review.ranges([1, 2, 3], [1, 2, 3]), (3, 3, 3))
        trail = list(range(30))
        self.assertEqual(span_review.ranges([1, 2] + trail, [1, 3, 4] + trail), (1, 10, 11))
        with self.assertRaises(ValueError):
            span_review.ranges([1], [2])
        before, after = span_review.alternatives({"k": "甲乙", "j": "丙丁"}, [trial(2, "丙", "庚")])
        self.assertTrue(before.endswith("甲乙\n丙丁\n\n"))
        self.assertTrue(after.endswith("甲乙\n庚丁\n\n"))
        with self.assertRaises(ValueError):
            span_review.alternatives({"k": "甲乙", "j": "丙丁"}, [trial(1, "乙丙", "丙丁")])


class SpanSelectionTests(unittest.TestCase):
    def test_support_and_visual_gate(self):
        item = dict(source=[1], cost=-2.0)
        self.assertFalse(spans.supported(item, "point"))
        item["source"].append(2)
        self.assertTrue(spans.supported(item, "samples"))
        item["cost"] = 0.0
        self.assertTrue(spans.supported(item, "point"))
        self.assertFalse(spans.supported(item, "samples"))

    def test_clipped_neighbor_gain_and_unscored_changes(self):
        item = trial(1, "甲乙", "甲丁")
        checks = [(-1, -20, 0), (0, -2, -3), (1, -9, -3)]
        self.assertEqual(spans.local_gain(item, checks), dict(masked=8.0, floor=-3.0, count=1))
        for bad in (checks[:2], checks + checks, [*checks, (2, float("nan"), 0)]):
            with self.assertRaises(ValueError):
                spans.local_gain(item, bad)

    def test_account_for_all_prefilters_without_modifying_proposals(self):
        items = [
            dict(i=0, new="乙", source=[1], cost=-2),
            dict(i=1, new="庚", source=[1, 2], cost=0),
            dict(i=2, new="甲", source=[1, 2], cost=-2),
            dict(i=2, new="丙", source=[1, 2], cost=-2),
        ]
        pred = {"x": "甲", "y": "乙丁"}
        misses = spans.skipped_proposals(pred, items, "samples", items[-1:])
        self.assertEqual([s["reason"] for s in misses], ["support", "visual", "masked"])
        self.assertEqual([(s["id"], s["position"]) for s in misses], [("x", 1), ("y", 1), ("y", 2)])
        self.assertTrue(all("reason" not in s for s in items))

    def test_competing_edits_and_locking(self):
        pred = {"line": "甲乙丙丁"}
        items = [
            trial(0, "甲", "乙"),
            trial(1, "乙丙", "丙甲"),
            trial(2, "丙", "丁"),
            trial(3, "丁", "甲", floor=-9),
        ]
        result, log = spans.select(pred, items, [10, 8, 6, 50])
        self.assertEqual(result, {"line": "乙乙丁丁"})
        self.assertEqual([x["decision"] for x in log], ["apply", "nearby", "apply", "weak"])
        self.assertEqual(pred["line"], "甲乙丙丁")
        with self.assertRaisesRegex(ValueError, "inside"):
            spans.select({"a": "甲乙", "b": "丙丁"}, items, [1] * 4)
        with self.assertRaises(ValueError):
            spans.select(pred, items, [1, 2])
        with self.assertRaises(ValueError):
            spans.select(pred, items, [1, 2, 3, float("nan")])

    def test_strict_second_pass_needs_both_gates(self):
        orig = {"a": "甲乙"}
        for score, floor, accepted in [(6.0, -2.0, True), (5.9, -2.0, False), (7.0, -2.4, False)]:
            item = trial(0, "甲乙", "丙丁", floor=floor)
            self.assertNotEqual(spans.select(orig, [item], [score])[0], orig)
            got, _ = spans.select(orig, [item], [score], second=True)
            self.assertEqual(got != orig, accepted)


class RepeatTests(unittest.TestCase):
    def test_copy_only_from_distinct_other_lines_and_never_increase_prefix_cost(self):
        pred = {"x": "甲乙甲乙", "y": "丙丁己"}
        b = spans.prepare(pred, CHARS, np.zeros((7, len(CHARS))), VOCAB, "point")
        self.assertFalse(list(span_repeat.seeds(pred, b)))
        pred["z"] = "甲乙"
        b = spans.prepare(pred, CHARS, np.zeros((9, len(CHARS))), VOCAB, "point")
        seeds = list(span_repeat.seeds(pred, b))
        self.assertIn((4, "甲乙", ["x", "z"]), seeds)
        b["M"][4, 0] = 0.1
        self.assertNotIn((4, "甲乙", ["x", "z"]), list(span_repeat.seeds(pred, b)))

    def test_expansion_does_not_change_input(self):
        pred = {"a": "甲乙", "b": "甲乙", "c": "丙丁己"}
        b = spans.prepare(pred, CHARS, np.zeros((7, len(CHARS))), VOCAB, "point")
        before = b["seq"].copy()

        def generate(alt):
            self.assertEqual(alt["text"][-3:], "甲乙己")
            self.assertEqual(alt["end"][6], 7)
            return [dict(i=6, new="辛")]

        out = span_repeat.expand(pred, b, VOCAB, generate)
        self.assertIn("甲乙辛", [x["new"] for x in out])
        np.testing.assert_array_equal(b["seq"], before)
        with self.assertRaisesRegex(ValueError, "outside"):
            span_repeat.expand(pred, b, VOCAB, lambda _: [dict(i=6, new="庚辛")])

    def test_visual_tie_break_only_among_supported_candidates(self):
        pred = {"x": "甲乙"}
        items = [
            trial(0, "甲乙", "乙丙", mask=12, cost=2),
            trial(0, "甲乙", "乙丁", mask=8, cost=1),
            trial(0, "甲乙", "乙戊", mask=1, cost=-5),
        ]
        result, rows = span_repeat.choose(pred, items, [12, 12, 1], 3)
        self.assertEqual(result, {"x": "乙丁"})
        self.assertTrue(rows[1]["ambiguous"])
        self.assertEqual([r["decision"] for r in rows], ["alternative", "apply", "weak"])
