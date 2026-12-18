import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaiclab.cards import export
from mosaiclab.workflow import digest


class Cards(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / "clues"
        self.folder.mkdir()
        self.matrix = np.array([[0.0, 2.12345, np.inf], [4.0, 0.0, 9.0]])
        np.savez_compressed(
            self.folder / "scores.npz",
            **{"0": self.matrix},
            charset=np.array("ABC"),
            line_ids=np.array(["one"]),
            log_freq=np.array([-2.0, -1.0, -3.0]),
        )
        self.clues = {
            "scores_sha256": digest(self.folder / "scores.npz"),
            "mode": "substitute",
            "inputs": {"topic": [], "dictionary": [], "substitutions.json": "missing"},
            "lines": [
                {
                    "id": "one",
                    "limit": 10,
                    "spans": [],
                    "slots": [
                        {"position": 1, "count": 2, "chars": "BA", "errors": [2.12345, 0]},
                        {"position": 2, "count": 3, "chars": "BAC", "errors": [0, 4, 9]},
                    ],
                }
            ],
        }
        self.write_clues()
        self.prediction = self.root / "prediction.json"
        self.prediction.write_text(json.dumps({"one": "AB"}))
        self.layouts = self.root / "layout"
        self.layouts.mkdir()
        (self.layouts / "layouts.json").write_text("{}")
        (self.layouts / "scores.npz").write_bytes(b"layout")
        self.paths = [
            {"text": "AB", "cost": 10.0},
            {"text": "BA", "cost": 15.0},
            {"text": "AA", "cost": 17.0},
        ]
        self.layout = {
            "charset": "ABC",
            "inputs": {"joint": {"sha256": "joint"}},
            "lines": [{"id": "one", "count": 2, "candidates": self.paths}],
        }
        self.matrices = [np.stack([self.matrix, self.matrix + 0.5, self.matrix + 1])]

    def write_clues(self):
        (self.folder / "clues.json").write_text(json.dumps(self.clues))

    def multi(self, out="out", **kwargs):
        with patch("mosaiclab.cards.load_layouts", return_value=(self.layout, self.matrices)):
            return export(
                self.folder, self.prediction, self.root / out, layouts=self.layouts, **kwargs
            )

    def test_hidden_cards_omit_raw_and_baseline(self):
        review = self.root / "blind"
        cards = self.multi(out="blind", hide_text=True)
        self.assertFalse((review / "prediction.json").exists())
        self.assertEqual(cards["one"]["base"], "□□")
        self.assertEqual([p["raw"] for p in cards["one"]["paths"]], ["□□", "□□"])
        self.assertIn("□□", (review / "short.txt").read_text(encoding="utf-8"))
        audit = json.loads((review / "audit.json").read_text())
        self.assertTrue(audit["hide_text"])
        self.assertNotIn("prediction.json", audit["outputs"])

    def test_original_slots_and_standalone_checker(self):
        cards = export(self.folder, self.prediction, self.root / "out")
        path = cards["one"]["paths"][0]
        self.assertEqual(path["slots"], [["BA", [2.123, 0]], ["BAC", [0, 4, 9]]])
        helper = self.root / "out/check.py"
        result = subprocess.run(
            [sys.executable, str(helper), "one", "AC"],
            cwd=self.root,
            check=True,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.stdout, "AC [(1, [], [0.0, 9.0])]\n")
        numbers = subprocess.check_output(
            [sys.executable, str(helper), "one", "12", "AC"], text=True
        )
        self.assertIn("12 [(1, ['11', '22'], [None, None])]", numbers)
        self.assertIn("AC [(1, [], [0.0, 9.0])]", numbers)
        top = subprocess.check_output([sys.executable, str(helper), "one", "--top", "1"], text=True)
        self.assertIn("1 B", top.splitlines())
        spec = importlib.util.spec_from_file_location("checker", helper)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.check("one", "A"), "want length 2, got 1")
        self.assertEqual(mod.check("one", "CC"), [(1, ["1C"], [None, 9.0])])
        audit = json.loads((self.root / "out/audit.json").read_text())
        self.assertEqual(audit["outputs"]["check.py"], digest(helper))

    def test_paths_threshold_order_and_scores(self):
        cards = self.multi(limit=4, max_cost=6)
        paths = cards["one"]["paths"]
        self.assertEqual([p["path"] for p in paths], [1, 2])
        self.assertEqual(paths[1]["cost"], 5)
        self.assertEqual(paths[0]["slots"], [["AB", [0, 2.123]], ["BA", [0, 4]]])
        self.assertEqual(paths[1]["slots"], [["AB", [0.5, 2.623]], ["B", [0.5]]])

    def test_mismatch_and_sensitive_sources_rejected(self):
        self.matrices[0][0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "matrix differs"):
            self.multi()
        self.matrices[0][0, 0, 0] = 0
        self.layout["lines"][0]["id"] = "other"
        with self.assertRaisesRegex(ValueError, "IDs"):
            self.multi()
        self.layout["lines"][0]["id"] = "one"
        self.clues["inputs"]["topic"] = ["hash"]
        self.write_clues()
        with self.assertRaisesRegex(ValueError, "topic or dictionary"):
            self.multi()
        self.clues["inputs"]["topic"] = []
        self.clues["inputs"]["dictionary"] = ["hash"]
        self.write_clues()
        with self.assertRaisesRegex(ValueError, "topic or dictionary"):
            self.multi()

    def test_joint_hash_checked_when_available(self):
        sub = self.root / "substitutions.json"
        sub.write_text(json.dumps({"joint_sha256": "joint"}))
        self.clues["inputs"]["substitutions.json"] = digest(sub)
        self.write_clues()
        self.multi()
        audit = json.loads((self.root / "out/audit.json").read_text())
        self.assertEqual(audit["layout_provenance"]["status"], "verified")
        self.layout["inputs"]["joint"]["sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different joint"):
            self.multi("out2")


if __name__ == "__main__":
    unittest.main()
