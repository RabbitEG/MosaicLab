import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

spec = importlib.util.spec_from_file_location(
    "masked_local", Path(__file__).resolve().parents[1] / "scripts/masked_local.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class MaskedLocal(unittest.TestCase):
    def test_vocab_uses_only_lf(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "vocab.txt"
            f.write_text("[CLS]\n[SEP]\n[MASK]\n[UNK]\n\u2028\n好\n", encoding="utf-8")
            self.assertEqual(mod.read_vocab(f)["好"], 5)
            self.assertEqual(mod.read_vocab(f)["\u2028"], 4)

    def test_candidate_filters_and_gains(self):
        chars = "甲乙丙丁A戊"
        vocab = {"甲": 0, "乙": 1, "丙": 2, "丁": 3, "A": 4}  # 戊 OOV
        text = "甲甲甲A甲"
        costs = np.array(
            [
                [0, 2, 30, 1, 0, 0],
                [0, 2, 1, 0, 0, 0],
                [np.inf, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 2, 1, 0, 0, 0],
            ],
            float,
        )
        # First position: 乙 passes both margins, 丙 exceeds visual limit.
        # Second: 乙 has inadequate language gain, 丁 has inadequate combined gain.
        # Last: 丁 has high language gain but combined gain below margin.
        scores = np.array(
            [
                [0, 4, 20, 0, 40],
                [0, 1.9, 1, 1.5, 50],
                [0, 8, 9, 10, 0],
                [0, 0, 0, 0, 0],
                [0, 3, 1, 0, 0],
            ],
            float,
        )
        costs[4, 1] = 4
        out, audit = mod.choose(
            text, costs, chars, vocab, scores, scale=2.5, margin=2, visual_limit=16
        )
        self.assertEqual(out, "乙甲甲A甲")
        self.assertEqual(len(audit), 1)
        self.assertAlmostEqual(audit[0]["language_gain"], 4)
        self.assertAlmostEqual(audit[0]["combined_gain"], 3.2)

    def test_original_nonzero_delta_and_threshold_inclusive(self):
        out, changes = mod.choose(
            "甲",
            np.array([[5.0, 6.0]]),
            "甲乙",
            {"甲": 0, "乙": 1},
            np.array([[0.0, 2.4]]),
            scale=2.5,
            margin=2,
            visual_limit=6,
        )
        self.assertEqual(out, "乙")
        self.assertAlmostEqual(changes[0]["combined_gain"], 2)

    def test_notices_keep_fields_and_interpret_between_lines(self):
        chars = "甲年，：乙"
        text = "3年甲甲"
        costs = np.zeros((4, len(chars)))
        vocab = {ch: i for i, ch in enumerate(chars)}
        scores = np.zeros_like(costs)
        scores[1, vocab["乙"]] = 10
        scores[2, vocab["："]] = 10
        scores[3, vocab["，"]] = 10
        out, changes = mod.choose(text, costs, chars, vocab, scores, notices=True)
        self.assertEqual(out, "3年：甲")
        self.assertEqual([c["position"] for c in changes], [3])
        self.assertEqual(
            mod.notice_context(["开头", "第一行", "第二行"], 1), ("开头。", "。第二行")
        )
        self.assertEqual(mod.notice_context(["天" * 40, "末尾"], 1), ("天" * 20, ""))

    def test_context_check_requires_better_image_and_language(self):
        vocab = {c: i for i, c in enumerate("甲乙丙")}
        scores = np.array([[0, 0.3, -1], [0, 1, -1], [0, -0.1, -1], [0, 1, 3], [0, 0.05, -1]])
        costs = np.array([[1, 0.2, 3], [0, 0.1, 3], [2, 0.1, 3], [2, 0.1, 1], [0.1, 0, 1]])
        result, changes = mod.context_changes("甲" * 5, costs, "甲乙丙", vocab, scores)
        self.assertEqual(result, "乙甲甲甲甲")
        self.assertEqual(len(changes), 1)
        self.assertAlmostEqual(changes[0]["combined_gain"], 0.62)
        self.assertEqual(changes[0]["position"], 1)
        with self.assertRaises(ValueError):
            mod.context_changes("甲" * 5, costs, "甲乙丙", vocab, scores, scale=0)

    def test_context_check_preserves_empty_and_unsupported_positions(self):
        text = "甲?乙丙"
        scores = np.tile([0.0, 3.0], (len(text), 1))
        costs = np.array([[np.inf, 0], [1, 0], [1, 0], [1, 0]])
        self.assertEqual(
            mod.context_changes(text, costs, "甲乙", {"甲": 0, "乙": 1}, scores), (text, [])
        )

    def test_main_with_mock_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            model = path / "model"
            model.mkdir()
            (model / "vocab.txt").write_text(
                "[CLS]\n[SEP]\n[MASK]\n[UNK]\n甲\n乙\n", encoding="utf-8"
            )
            (path / "substitutions.json").write_text(
                json.dumps(
                    {"charset": "甲乙", "lines": [{"id": "1", "text": "甲", "array": "line_1"}]},
                    ensure_ascii=False,
                )
            )
            np.savez(path / "deltas.npz", line_1=np.array([[0, 1]]))
            (path / "pred.json").write_text(json.dumps({"1": "甲"}, ensure_ascii=False))
            args = [
                "masked_local",
                str(path),
                "--model",
                str(model),
                "--prediction",
                str(path / "pred.json"),
                "--out",
                str(path / "output"),
            ]
            fake = SimpleNamespace(config=SimpleNamespace(vocab_size=6))
            with (
                patch.object(sys, "argv", args),
                patch.object(mod, "load_model", return_value=fake),
                patch.object(mod, "masked_scores", return_value=np.array([[0, 0, 0, 0, 0, 4]])),
            ):
                mod.main()
            output = json.loads((path / "output/prediction.json").read_text())
            audit = json.loads((path / "output/audit.json").read_text())
            self.assertEqual(output, {"1": "乙"})
            self.assertTrue(audit["lines"][0]["frozen_text_matches"])
            self.assertEqual(audit["lines"][0]["changes"][0]["position"], 1)

    def test_input_maps_by_id_not_prediction_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "substitutions.json").write_text(
                json.dumps(
                    {
                        "charset": "甲乙",
                        "lines": [
                            {"id": "one", "text": "甲", "array": "line_1"},
                            {"id": "two", "text": "乙", "array": "line_2"},
                        ],
                    },
                    ensure_ascii=False,
                )
            )
            np.savez(path / "deltas.npz", line_1=np.array([[0, 2]]), line_2=np.array([[8, 0]]))
            (path / "prediction.json").write_text(
                json.dumps({"two": "乙", "one": "甲"}, ensure_ascii=False)
            )
            _, prediction, arrays = mod.load_inputs(path, path / "prediction.json")
            self.assertEqual(prediction["one"], "甲")
            self.assertEqual(arrays["two"][0, 0], 8)
            (path / "prediction.json").write_text(
                json.dumps({"two": "乙乙", "one": "甲"}, ensure_ascii=False)
            )
            with self.assertRaises(ValueError):
                mod.load_inputs(path, path / "prediction.json")


if __name__ == "__main__":
    unittest.main()
