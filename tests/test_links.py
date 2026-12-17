import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaiclab import links


class LinksTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clues = self.root / "clues"
        self.clues.mkdir()
        self.row = {
            "id": "行一",
            "limit": 1,
            "slots": [
                {"position": 1, "count": 2, "chars": "甲丙", "errors": [0, 1]},
                {"position": 2, "count": 2, "chars": "乙丁", "errors": [0, 1]},
                {"position": 3, "count": 1, "chars": "丙", "errors": [0]},
            ],
            "spans": [
                {"position": 1, "length": 2, "count": 4, "words": ["甲乙", "丙丁"]},
                {"position": 2, "length": 2, "count": 1, "words": ["乙丙"]},
                {"position": 1, "length": 3, "count": 4, "words": ["甲乙丙"]},
            ],
        }
        self.save()
        self.d1 = self.root / "base.yaml"
        self.d2 = self.root / "ext.yaml"
        self.d1.write_text(
            "甲乙\tjia yi\t2\n丙丁\tx\t3\n甲乙丙\tx\t5\n甲丁丙\tx\t8\n", encoding="utf8"
        )
        self.d2.write_text("甲乙\tx\t4\n", encoding="utf8")
        self.topic = self.root / "topic.txt"
        self.topic.write_text("甲乙丙 甲乙", encoding="utf8")
        self.freq = self.root / "freq.tsv"
        self.freq.write_text("甲乙\t5\n甲丁\t1\n", encoding="utf8")
        self.terms = self.root / "terms.txt"
        self.terms.write_text("丙丁\n", encoding="utf8")

    def save(self, ids=None, shape=(3, 4)):
        (self.clues / "clues.json").write_text(
            json.dumps({"lines": [self.row]}, ensure_ascii=False), encoding="utf8"
        )
        np.savez(
            self.clues / "scores.npz",
            charset=np.array("甲乙丙丁"),
            line_ids=np.array(ids or ["行一"]),
            **{"0": np.zeros(shape)},
        )

    def test_game_order_filters_and_inputs(self):
        result = links.build(
            self.clues,
            self.root / "out",
            [self.d1, self.d2],
            topic=[self.topic],
            topic_counts=[self.freq],
            terms=[self.terms],
            game_words=1,
            slot_limit=1,
        )
        row = result[0]
        self.assertEqual(row["slots"], ["甲", "乙", "丙"])
        self.assertEqual(row["groups"][0]["official"], ["丙丁"])
        self.assertEqual(len(row["groups"][0]["topic"]), 1)
        self.assertEqual(next(m["frequency"] for m in row["matches"] if m["word"] == "甲乙"), 7)
        self.assertNotIn("甲丁", row["groups"][0]["topic"])
        self.assertEqual(links.dictionary_counts([self.d1, self.d2])["甲乙"], 6)
        self.assertTrue((self.root / "out" / "summary.txt").is_file())
        self.assertIn("行一", (self.root / "out" / "links.json").read_text(encoding="utf8"))

    def test_connections_cli_and_rare_span(self):
        out = self.root / "out"
        subprocess.run(
            [
                str(Path(__import__("sys").executable)),
                "-m",
                "mosaiclab.links",
                str(self.clues),
                "--out",
                str(out),
                "--dictionary",
                str(self.d1),
                "--dictionary",
                str(self.d2),
                "--topic",
                str(self.topic),
                "--style",
                "connections",
            ],
            check=True,
        )
        data = json.loads((out / "links.json").read_text(encoding="utf8"))
        groups = data["lines"][0]["groups"]
        self.assertIn({"position": 2, "length": 2, "kind": "rare", "words": ["乙丙"]}, groups)
        self.assertEqual(next(g["words"] for g in groups if g["kind"] == "pairs"), ["甲乙", "丙丁"])
        self.assertEqual(
            next(g["words"] for g in groups if g["kind"] == "completion"), ["甲丁丙", "甲乙丙"]
        )

    def test_reject_misalignment_and_ineligible_span(self):
        self.save(ids=["其他"])
        with self.assertRaises(ValueError):
            links.load_clues(self.clues)
        self.row["spans"][0]["words"] = ["甲乙"]
        self.row["slots"][0]["errors"][0] = 2
        self.save()
        with self.assertRaises(ValueError):
            links.load_clues(self.clues)
        self.row["slots"][0]["errors"][0] = 0
        self.save(shape=(2, 4))
        with self.assertRaises(ValueError):
            links.load_clues(self.clues)
        self.row["spans"][0]["words"] = ["甲甲"]
        self.save()
        with self.assertRaises(ValueError):
            links.load_clues(self.clues)

    def test_detect_mismatched_matrix(self):
        path = self.clues / "clues.json"
        record = json.loads(path.read_text())
        record["scores_sha256"] = "0" * 64
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "hash"):
            links.load_clues(self.clues)

    def test_fill_keeps_all_rows_and_orders_groups(self):
        second = dict(self.row, id="other")
        (self.clues / "clues.json").write_text(
            json.dumps({"lines": [self.row, second]}, ensure_ascii=False), encoding="utf8"
        )
        np.savez(
            self.clues / "scores.npz",
            charset=np.array("甲乙丙丁"),
            line_ids=np.array(["行一", "other"]),
            **{"0": np.zeros((3, 4)), "1": np.zeros((3, 4))},
        )
        with self.d2.open("a", encoding="utf8") as f:
            f.write("甲丁\n甲乙丙丁\tx\t9\n")
        out = self.root / "fill"
        subprocess.run(
            [
                __import__("sys").executable,
                "-m",
                "mosaiclab.links",
                str(self.clues),
                "--out",
                str(out),
                "--dictionary",
                str(self.d1),
                "--dictionary",
                str(self.d2),
                "--topic",
                str(self.topic),
                "--style",
                "fill",
            ],
            check=True,
        )
        data = json.loads((out / "links.json").read_text(encoding="utf8"))
        self.assertEqual([row["id"] for row in data["lines"]], ["行一", "other"])
        self.assertEqual(data["limits"]["slot"], 6)
        groups = data["lines"][0]["groups"]
        self.assertEqual(
            [(g["position"], g["kind"]) for g in groups],
            [(1, "topic"), (1, "completion"), (1, "pairs"), (1, "pairs")],
        )
        self.assertEqual(groups[1]["words"], ["甲丁丙", "甲乙丙"])
        self.assertEqual(groups[2]["words"], ["甲乙"])
        self.assertEqual(groups[3]["words"], ["丙丁"])
        self.assertNotIn("甲丁", links.dictionary_counts([self.d2], fill=True))
        self.assertNotIn("甲乙丙丁", links.dictionary_counts([self.d2], fill=True))

    def test_output_does_not_overwrite(self):
        out = self.root / "out"
        out.mkdir()
        (out / "existing").write_text("keep")
        with self.assertRaises(ValueError):
            links.build(self.clues, out, [self.d1])
        self.assertEqual((out / "existing").read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
