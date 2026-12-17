import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaiclab.consensus import run_consensus
from mosaiclab.workflow import digest, read_json, write_json

path = Path(__file__).resolve().parents[1] / "scripts/margin_review.py"
spec = importlib.util.spec_from_file_location("margin_review", path)
margin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(margin)


class MarginTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "sub"
        self.folder.mkdir()
        self.chars = "甲乙丙丁戊己辛1"
        self.base = self.root / "base.json"
        self.current = self.root / "current.json"
        write_json(self.base, {"a": "甲乙丙丁戊己"})
        write_json(self.current, {"a": "甲乙丙辛戊己"})
        matrix = np.full((6, len(self.chars)), np.inf)
        for pos, char in enumerate("甲乙丙丁戊己"):
            matrix[pos, self.chars.index(char)] = 0
        for pos, char, cost in (
            (0, "乙", 1.5),
            (1, "甲", 2.0),
            (2, "丁", 2.01),
            (3, "丙", 1.2),
            (4, "1", 1.5),
        ):
            matrix[pos, self.chars.index(char)] = cost
        np.savez_compressed(self.folder / "deltas.npz", line_1=matrix)
        write_json(
            self.folder / "substitutions.json",
            {
                "charset": self.chars,
                "limit": 1.0,
                "deltas_sha256": digest(self.folder / "deltas.npz"),
                "lines": [{"id": "a", "text": "甲乙丙丁戊己", "array": "line_1"}],
            },
        )
        proposal = {"a": "乙甲丁丙1己"}
        p1, p2 = self.root / "one.json", self.root / "two.json"
        write_json(p1, proposal)
        write_json(p2, proposal)
        vote_folder = self.root / "vote"
        run_consensus(self.folder, self.base, [p1, p2], vote_folder)
        self.vote = vote_folder / "audit.json"
        self.model, self.causal = self.root / "bert", self.root / "causal"
        self.model.mkdir()
        self.causal.mkdir()
        (self.model / "vocab.txt").write_text("[UNK]\n", encoding="utf-8")
        (self.model / "model.safetensors").write_bytes(b"mock")
        (self.causal / "model.safetensors").write_bytes(b"mock")

    def call(self, out="out"):
        return margin.review(
            self.folder,
            self.vote,
            self.current,
            self.model,
            self.causal,
            self.root / out,
            threads=2,
        )

    def test_scores_boundaries_current_and_offline(self):
        def make_scorer(model, vocab, before, after):
            def compare(text, variant, lo, hi):
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
                delta = np.zeros(hi - lo)
                at = next(i for i, (a, b) in enumerate(zip(text, variant)) if a != b)
                delta[at - lo] = 2.0 if at == 0 else 1.99
                return delta

            return compare

        with (
            patch.object(margin, "read_vocab", return_value={}),
            patch.object(margin, "load_model", return_value=object()) as bert,
            patch.object(margin, "scorer", side_effect=make_scorer),
            patch.object(
                margin, "LocalCausalScorer", return_value=lambda *args: [0.0, 2.0]
            ) as causal,
        ):
            result = self.call()
        self.assertEqual(result, {"a": "乙乙丙辛戊己"})
        self.assertEqual(read_json(self.root / "out/prediction.json"), result)
        items = read_json(self.root / "out/audit.json")["items"]
        self.assertEqual(
            [(x["position"], x["reason"]) for x in items],
            [(1, "accepted"), (2, "language_rejected"), (4, "current_changed")],
        )
        self.assertEqual(items[0]["bert"], 2.0)
        self.assertEqual(items[0]["around"], 2.0)
        self.assertEqual(items[0]["causal"], 2.0)
        self.assertEqual(items[1]["cost"], 2.0)  # inclusive visual upper boundary
        bert.assert_called_once_with(self.model, 2)
        causal.assert_called_once_with(self.causal, 8, 2)
        self.assertEqual(read_json(self.base), {"a": "甲乙丙丁戊己"})
        self.assertEqual(read_json(self.current), {"a": "甲乙丙辛戊己"})

    def test_each_language_gain_is_required(self):
        for which in ("bert", "around", "causal"):
            with self.subTest(which=which):

                def make_scorer(model, vocab, before, after):
                    def compare(text, variant, lo, hi):
                        at = next(i for i, (a, b) in enumerate(zip(text, variant)) if a != b)
                        delta = np.zeros(hi - lo)
                        delta[at - lo] = 1.9 if which == "bert" else 2.0
                        if which == "around":
                            delta[(at - lo + 1) % len(delta)] = -0.1
                        return delta

                    return compare

                causal_scores = [0.0, 1.9 if which == "causal" else 2.0]
                with (
                    patch.object(margin, "read_vocab", return_value={}),
                    patch.object(margin, "load_model", return_value=object()),
                    patch.object(margin, "scorer", side_effect=make_scorer),
                    patch.object(
                        margin, "LocalCausalScorer", return_value=lambda *args: causal_scores
                    ),
                ):
                    self.assertEqual(self.call(out="result-" + which), {"a": "甲乙丙辛戊己"})
                audit = read_json(self.root / ("result-" + which) / "audit.json")
                self.assertEqual(audit["items"][0]["reason"], "language_rejected")

    def test_missing_vocab_and_nonfinite_scores(self):
        with (
            patch.object(margin, "read_vocab", return_value={}),
            patch.object(margin, "load_model", return_value=object()),
            patch.object(margin, "scorer", return_value=lambda *args: None),
            patch.object(margin, "LocalCausalScorer", return_value=lambda *args: [0.0, 2.0]),
        ):
            self.assertEqual(self.call(), {"a": "甲乙丙辛戊己"})
        self.assertEqual(
            read_json(self.root / "out/audit.json")["items"][0]["reason"], "missing_vocabulary"
        )
        with (
            patch.object(margin, "read_vocab", return_value={}),
            patch.object(margin, "load_model", return_value=object()),
            patch.object(margin, "scorer", return_value=lambda *args: np.full(3, np.nan)),
            patch.object(margin, "LocalCausalScorer", return_value=lambda *args: [0.0, 2.0]),
        ):
            with self.assertRaisesRegex(ValueError, "scores"):
                self.call("bad-score")
        self.assertFalse((self.root / "bad-score").exists())

    def test_tampered_vote_data_and_evidence_rejected(self):
        pristine = read_json(self.vote)
        for case in (
            "matrix_hash",
            "table_hash",
            "vote_cost",
            "before",
            "votes",
            "selected",
            "position",
            "model_hash",
            "prediction_hash",
        ):
            with self.subTest(case=case):
                vote = read_json(self.vote)
                if case == "matrix_hash":
                    vote["deltas_sha256"] = "bad"
                if case == "table_hash":
                    vote["substitutions_sha256"] = "bad"
                if case == "vote_cost":
                    vote["lines"][0]["positions"][0]["cost"] = 1.4
                if case == "before":
                    vote["lines"][0]["positions"][0]["before"] = "乙"
                if case == "votes":
                    vote["lines"][0]["positions"][0]["votes"] = 1
                if case == "selected":
                    vote["lines"][0]["selected"] = "乙乙丙丁戊己"
                if case == "position":
                    vote["lines"][0]["positions"][0]["position"] = 99
                if case == "model_hash":
                    vote["proposals"][0]["sha256"] = "bad"
                if case == "prediction_hash":
                    vote["prediction_sha256"] = "bad"
                write_json(self.vote, vote)
                with self.assertRaises(ValueError):
                    self.call(out="invalid")
                self.assertFalse((self.root / "invalid").exists())
                write_json(self.vote, pristine)
        np.savez_compressed(self.folder / "deltas.npz", line_1=np.zeros((6, len(self.chars))))
        with self.assertRaises(ValueError):
            self.call(out="invalid")

    def test_cli_parser_routes_inputs_and_threads(self):
        out = self.root / "cli"
        with (
            patch.object(margin, "read_vocab", return_value={}),
            patch.object(margin, "load_model", return_value=object()) as bert,
            patch.object(margin, "scorer", return_value=lambda *args: None),
            patch.object(margin, "LocalCausalScorer", return_value=lambda *args: [0.0, 2.0]),
        ):
            margin.main(
                [
                    str(self.folder),
                    str(self.vote),
                    str(self.current),
                    "--model",
                    str(self.model),
                    "--causal",
                    str(self.causal),
                    "--out",
                    str(out),
                    "--threads",
                    "3",
                ]
            )
        bert.assert_called_once_with(self.model, 3)
        self.assertEqual(read_json(out / "prediction.json"), {"a": "甲乙丙辛戊己"})

    def test_no_jobs_never_loads_models_and_validates_output(self):
        # All narrow exceptions have already been changed in the current text.
        write_json(self.current, {"a": "辛辛丙辛戊己"})
        with (
            patch.object(margin, "load_model", side_effect=AssertionError("unnecessary")),
            patch.object(margin, "LocalCausalScorer", side_effect=AssertionError("unnecessary")),
        ):
            self.assertEqual(self.call(), {"a": "辛辛丙辛戊己"})
        with self.assertRaises(ValueError):
            self.call()
        with self.assertRaises(ValueError):
            margin.review(
                self.folder,
                self.vote,
                self.current,
                self.model,
                self.causal,
                self.root / "other",
                threads=0,
            )


if __name__ == "__main__":
    unittest.main()
