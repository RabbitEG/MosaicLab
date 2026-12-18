import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mosaiclab.card_rerank import describe, generate, possible, rank, run
from mosaiclab.workflow import digest


def card(base, paths):
    return {
        "base": base,
        "paths": [
            {"path": number, "cost": cost, "slots": [[chars, values] for chars, values in slots]}
            for number, cost, slots in paths
        ],
    }


class PossibleTests(unittest.TestCase):
    def test_returns_only_whole_compatible_paths_with_per_character_costs(self):
        data = card(
            "甲乙",
            [
                (1, 1.5, [("甲丙", [0.0, 3.0]), ("乙丁", [2.0, 4.0])]),
                (2, 2.5, [("丙", [5.0]), ("乙", [6.0])]),
            ],
        )
        self.assertEqual(list(possible(data, "丙乙")), [(1, 1.5, [3.0, 2.0]), (2, 2.5, [5.0, 6.0])])
        self.assertEqual(list(possible(data, "甲丁")), [(1, 1.5, [0.0, 4.0])])
        self.assertEqual(list(possible(data, "甲戊")), [])
        self.assertEqual(list(possible(data, "甲")), [])


class GenerateTests(unittest.TestCase):
    def test_disjoint_edit_groups_and_whole_proposal_are_deduplicated(self):
        base = "甲乙丙丁戊己庚"
        proposed = "壬乙丙丁戊己癸"
        data = card(
            base,
            [
                (
                    1,
                    0.0,
                    [
                        ("甲壬", [0, 1]),
                        ("乙", [0]),
                        ("丙", [0]),
                        ("丁", [0]),
                        ("戊", [0]),
                        ("己", [0]),
                        ("庚癸", [0, 1]),
                    ],
                )
            ],
        )
        result = generate(data, [proposed, proposed])
        self.assertIsInstance(result, list)
        self.assertEqual(result[0], base)
        self.assertEqual(set(result), {base, "壬乙丙丁戊己庚", "甲乙丙丁戊己癸", proposed})
        self.assertEqual(len(result), len(set(result)))
        self.assertEqual(result[1:], sorted(result[1:]))

    def test_each_result_must_fit_one_entire_path(self):
        data = card(
            "AB",
            [
                (1, 0, [("A", [0]), ("BD", [0, 1])]),
                (2, 1, [("AC", [0, 1]), ("B", [0])]),
            ],
        )
        result = generate(data, ["CD", "CD"])
        self.assertEqual(set(result), {"AB", "AD", "CB"})
        self.assertNotIn("CD", result)
        for text in result:
            self.assertTrue(list(possible(data, text)))

    def test_dates_weekdays_and_numbered_markers_are_protected(self):
        base = "1月（周一）2、甲"
        proposal = "3月（周二）4、乙"
        slots = []
        for a, b in zip(base, proposal, strict=True):
            chars = "".join(dict.fromkeys(a + b))
            slots.append((chars, [0] * len(chars)))
        data = card(base, [(1, 0, slots)])
        self.assertEqual(generate(data, [proposal, proposal]), [base, "1月（周一）2、乙"])

    def test_unsupported_base_returns_only_base_as_list(self):
        data = card("甲乙", [(1, 0, [("丙", [0]), ("乙丁", [0, 1])])])
        self.assertEqual(generate(data, ["丙丁"]), ["甲乙"])
        self.assertEqual(generate(card("甲", []), ["乙"]), ["甲"])

    def test_rejects_mismatched_proposal_lengths(self):
        data = card("甲乙", [(1, 0, [("甲", [0]), ("乙", [0])])])
        with self.assertRaises(ValueError):
            generate(data, ["甲"])


class RankTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            {"text": "甲", "prior": 3.0, "visual": 4.0, "votes": 2, "path": 1},
            {"text": "乙", "prior": 3.0, "visual": 7.0, "votes": 3, "path": 1},
            {"text": "丙", "prior": 3.0, "visual": 0.0, "votes": 1, "path": 1},
        ]

    def test_net_gain_and_margin(self):
        selected, evaluated = rank(self.items, [10.0, 15.0, 11.0], margin=4)
        # 乙: 5 language + 2 votes - 3 visual = 4.
        # 丙: 1 language - 2 votes + 4 visual = 3.
        self.assertEqual(selected, "乙")
        self.assertIsInstance(evaluated, list)
        self.assertEqual([row["gain"] for row in evaluated], [0, 4, 3])
        self.assertEqual([row["language_delta"] for row in evaluated], [0, 5, 1])
        self.assertEqual([row["path"] for row in evaluated], [1, 1, 1])
        self.assertEqual(rank(self.items, [10.0, 15.0, 11.0], margin=4.01)[0], "甲")
        self.assertNotIn("gain", self.items[0])

    def test_edit_guard_requires_gain_and_separation(self):
        items = [dict(self.items[0], text=text) for text in ("AB", "CD", "CB")]
        for values, expected in [
            ([0, 7, 1], "AB"),
            ([0, 8, 5], "AB"),
            ([0, 8, 4], "CD"),
            ([0, 0, 4], "CB"),
        ]:
            winner, records = rank(items, values, guard_edits=True)
            self.assertEqual(winner, expected)
            best = max(records, key=lambda x: x["gain"])
            self.assertEqual(best["runner_gap"], max(values) - sorted(values)[1])
            self.assertEqual(best["changes"], 1 if best["text"] == "CB" else 2)
        self.assertEqual(rank(items, [0, 1, 1], 0, guard_edits=True)[0], "AB")
        self.assertEqual(rank(items[:1], [0], guard_edits=True)[0], "AB")

    def test_cannot_compare_independent_visual_minima(self):
        self.items[1]["path"] = 2
        with self.assertRaisesRegex(ValueError, "share a layout"):
            rank(self.items, [0, 100, 0])

    def test_baseline_wins_ties(self):
        selected, _ = rank(self.items, [0, 1, -2], margin=0)
        self.assertEqual(selected, "甲")

    def test_invalid_scorer_outputs_and_margins(self):
        for scores in ([], [0], [0, 1, 2, 3], [0, float("nan"), 0], [0, float("inf"), 0]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                rank(self.items, scores)
        for margin in (-1, float("nan"), float("inf")):
            with self.subTest(margin=margin), self.assertRaises(ValueError):
                rank(self.items, [0, 1, 2], margin=margin)
        with self.assertRaises(ValueError):
            rank([], [])


class RunTests(unittest.TestCase):
    def test_describe_stays_on_first_baseline_path(self):
        data = card(
            "甲乙",
            [
                (1, 3.0, [("甲丙", [0, 9]), ("乙", [0])]),
                (2, 1.0, [("丙", [3]), ("乙", [0])]),
            ],
        )
        item = describe(data, ["丙乙", "甲乙", "丙乙"], "丙乙")
        self.assertEqual((item["path"], item["prior"], item["votes"]), (1, 3, 5))
        self.assertAlmostEqual(item["visual"], 3 * math.log(4))
        data["paths"][0]["slots"][0] = ["甲", [0]]
        self.assertIsNone(describe(data, ["丙乙"], "丙乙"))

    def test_clipped_baseline_is_audited_and_skips_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cards.json").write_text("cards")
            files = [root / f"reply{i}.json" for i in range(3)]
            for file in files:
                file.write_text(file.name)
            cards = {"row": card("AA", [(1, 0, [("B", [0]), ("A", [0])])])}
            scorer = Mock()
            with patch("mosaiclab.card_rerank.inputs", return_value=(cards, [{"row": "BA"}] * 3)):
                with self.assertWarnsRegex(UserWarning, "outside the available"):
                    result = run(root, files, root / "out", scorer, guard_edits=True)
            scorer.assert_not_called()
            self.assertEqual(result, {"row": "AA"})
            audit = json.loads((root / "out/review.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["lines"]["row"]["skipped"], "baseline_outside_paths")

    def test_run_uses_original_image_context_and_writes_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packet = root / "packet"
            packet.mkdir()
            (packet / "cards.json").write_text("cards")
            files = [root / f"reply{i}.json" for i in range(3)]
            for file in files:
                file.write_text(file.name)
            data = card("甲乙", [(1, 0, [("甲丙", [0, 0]), ("乙", [0])])])
            cards = {"a": data, "b": data}
            replies = [
                {"a": "丙乙", "b": "丙乙"},
                {"a": "丙乙", "b": "丙乙"},
                {"a": "甲乙", "b": "甲乙"},
            ]
            scorer = Mock(return_value=([[0, 10], [0, 10]], {"name": "stub"}))
            out = root / "out"
            with patch("mosaiclab.card_rerank.inputs", return_value=(cards, replies)):
                result = run(packet, files, out, scorer)
            self.assertEqual(result, {"a": "丙乙", "b": "丙乙"})
            scorer.assert_called_once_with(
                [
                    (["甲乙\n", "丙乙\n"], ""),
                    (["甲乙\n", "丙乙\n"], "甲乙\n"),
                ]
            )
            audit = json.loads((out / "review.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["model"], {"name": "stub"})
            self.assertEqual(audit["cards_sha256"], digest(packet / "cards.json"))
            self.assertEqual(audit["reply_sha256"], [digest(f) for f in files])
            self.assertEqual(audit["prediction_sha256"], digest(out / "prediction.json"))


if __name__ == "__main__":
    unittest.main()
