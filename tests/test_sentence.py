import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaiclab import sentence
from mosaiclab.workflow import digest, read_json, write_json


class SentenceSelection(unittest.TestCase):
    def test_qualification_deduplicates_and_reports_all_slot_failures(self):
        matrix = np.array([[0.0, 1.0], [0.0, np.inf]])
        records = sentence.qualify(
            [{"x": ["乙甲", "甲丙", "甲"]}, {"x": ["乙甲", "甲乙", "甲甲甲"]}],
            "x",
            matrix,
            {"甲": 0, "乙": 1},
            1.0,
        )
        self.assertEqual(
            records[0],
            dict(
                text="乙甲",
                sources=[dict(model=1, rank=1), dict(model=2, rank=1)],
                eligible=True,
                misses=[],
            ),
        )
        self.assertEqual(
            [r["misses"][0]["reason"] for r in records[1:]],
            [
                "outside_charset",
                "missing_character",
                "unsupported_or_unsampled",
                "outside_measurement",
            ],
        )
        matrix[0, 1] = 1.01
        self.assertEqual(
            sentence.qualify([{"x": ["乙甲"]}], "x", matrix, {"甲": 0, "乙": 1}, 1)[0]["misses"][0][
                "reason"
            ],
            "above_limit",
        )

    def test_selection_preserves_original_for_uncertainty(self):
        good = dict(
            text="乙",
            eligible=True,
            sources=[dict(model=1, rank=1)],
            measurement={"score": 1},
            delta=-1,
            ink_delta=-1,
        )
        tests = [
            ([], ("甲", "no_eligible_proposal")),
            ([good | {"eligible": False}], ("甲", "no_eligible_proposal")),
            ([good, good | {"text": "丙"}], ("甲", "competing_proposals")),
            ([good | {"text": "甲"}], ("甲", "unchanged")),
            ([good | {"sources": [dict(model=1, rank=2)]}], ("甲", "not_ranked_first")),
            ([good | {"measurement": None}], ("甲", "unscored_layout")),
            ([good | {"delta": 0}], ("甲", "no_visual_gain")),
            ([good | {"ink_delta": 0}], ("甲", "no_visual_gain")),
            ([good | {"delta": float("nan")}], ("甲", "no_visual_gain")),
            ([good], ("乙", "accepted")),
            (
                [good | {"sources": [dict(model=1, rank=2), dict(model=2, rank=1)]}],
                ("乙", "accepted"),
            ),
        ]
        for records, expected in tests:
            with self.subTest(expected=expected, records=records):
                self.assertEqual(sentence.select("甲", records), expected)


class SentenceReview(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.job = self.root / "job.json"
        self.joint_path = self.root / "joint.json"
        self.prediction = self.root / "base.json"
        self.proposal = self.root / "proposal.json"
        self.table = self.root / "table"
        self.table.mkdir()
        for path in (self.job, self.joint_path, self.prediction):
            write_json(path, {})
        write_json(self.proposal, {"line": ["乙甲"]})
        self.joint = dict(
            charset="甲乙",
            lines=[dict(id="line", candidates=[dict(text="甲甲"), dict(text="乙甲")])],
            grid={},
            font_index=0,
            width_first=dict(half_end=True),
        )
        self.meta = dict(
            joint_sha256=digest(self.joint_path),
            charset="甲乙",
            limit=1,
            lines=[dict(id="line", text="甲甲", slots=[{}, {}], array="0")],
        )
        self.matrix = np.array([[0.0, 0.5], [0.0, 0.5]])
        self.write_table()
        self.load = patch.object(
            sentence, "load_job", return_value=(self.joint, {"line": "甲甲"}, "image", "font")
        )
        self.load.start()
        self.addCleanup(self.load.stop)

    def write_table(self):
        np.savez(self.table / "deltas.npz", **{"0": self.matrix})
        self.meta["deltas_sha256"] = digest(self.table / "deltas.npz")
        write_json(self.table / "substitutions.json", self.meta)

    def run_review(self, proposals=None):
        return sentence.review(
            self.job,
            self.joint_path,
            self.table,
            self.prediction,
            [self.proposal] if proposals is None else proposals,
            self.root / "out",
        )

    def test_success_writes_audit_and_uses_matching_layout(self):
        def measure(image, row, grid, font, font_index, base, eligible, half):
            self.assertEqual(row["candidates"], [dict(text="甲甲")])
            self.assertEqual((base, half), ("甲甲", True))
            return {"score": 10}, [dict(measurement={"score": 8}, delta=-2, ink_delta=-1)]

        with patch.object(sentence, "measure_alternatives", side_effect=measure):
            self.assertEqual(self.run_review(), {"line": "乙甲"})
        self.assertEqual(read_json(self.root / "out/prediction.json"), {"line": "乙甲"})
        audit = read_json(self.root / "out/audit.json")
        self.assertEqual(audit["inputs"]["table"], digest(self.table / "substitutions.json"))
        self.assertEqual(audit["inputs"]["proposals"], [digest(self.proposal)])
        self.assertEqual(audit["lines"][0]["reason"], "accepted")
        self.assertEqual(audit["lines"][0]["proposals"][0]["sources"], [dict(model=1, rank=1)])

    def test_missing_layout_measurements_preserve_original(self):
        with patch.object(sentence, "measure_alternatives", return_value=(None, [])):
            self.assertEqual(self.run_review(), {"line": "甲甲"})
        audit = read_json(self.root / "out/audit.json")
        self.assertEqual(audit["lines"][0]["reason"], "unscored_layout")

    def test_invalid_proposal_files_are_rejected(self):
        for content in ([], {}, {"other": ["乙甲"]}, {"line": "乙甲"}, {"line": [1]}):
            with self.subTest(content=content):
                write_json(self.proposal, content)
                with self.assertRaises(ValueError):
                    self.run_review()
        write_json(self.proposal, {"line": ["乙甲"]})
        for proposals in ([], [self.proposal, self.proposal.parent / "." / self.proposal.name]):
            with self.subTest(proposals=proposals), self.assertRaises(ValueError):
                self.run_review(proposals)
        self.assertFalse((self.root / "out").exists())

    def test_invalid_table_metadata_and_matrix_are_rejected(self):
        for key, value in (
            ("limit", True),
            ("limit", -1),
            ("joint_sha256", "wrong"),
            ("charset", "甲甲"),
        ):
            with self.subTest(key=key, value=value):
                old = self.meta[key]
                self.meta[key] = value
                self.write_table()
                with self.assertRaises(ValueError):
                    self.run_review()
                self.meta[key] = old
        self.meta["lines"][0]["id"] = "wrong"
        self.write_table()
        with self.assertRaises(ValueError):
            self.run_review()
        self.meta["lines"][0]["id"] = "line"
        self.meta["lines"][0]["slots"] = [{}]
        self.write_table()
        with self.assertRaises(ValueError):
            self.run_review()
        self.meta["lines"][0]["slots"] = [{}, {}]
        self.matrix[0, 0] = -1
        self.write_table()
        with self.assertRaises(ValueError):
            self.run_review()
        self.assertFalse((self.root / "out").exists())

    def test_hash_mismatch_and_unknown_layout_are_rejected(self):
        (self.table / "deltas.npz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.run_review()
        self.write_table()
        self.meta["lines"][0]["layout_text"] = "丙丙"
        self.write_table()
        with self.assertRaises(ValueError):
            self.run_review()
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
