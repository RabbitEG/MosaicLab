import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "constrained_local.py"
spec = importlib.util.spec_from_file_location("constrained_local_tested", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class StubTokens:
    decoded = ["甲", "乙", "甲乙"]
    model_files = {"config.json": "stub-hash"}

    def __init__(self, model, threads, *, chat=False):
        if threads < 1:
            raise ValueError("invalid threads")
        self.chat = chat

    def __call__(self, prefixes, legal):
        logp = [-0.5, -0.5, -0.2]
        return np.array([[logp[int(i)] for i in legal] for _ in prefixes])


class ConstrainedLocalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "clues"
        self.folder.mkdir()
        self.model = self.root / "model"
        self.model.mkdir()
        self.out = self.root / "out"

        def row(name, slots):
            return {
                "id": name,
                "limit": 1,
                "slots": [
                    {"position": i, "count": len(chars), "chars": chars, "errors": [0] * len(chars)}
                    for i, chars in enumerate(slots, 1)
                ],
                "spans": [],
            }

        data = {
            "inputs": {"image": "synthetic"},
            "lines": [
                row("proposed", ["甲乙", "乙"]),
                row("long", ["甲"] * 3),
                row("gap", ["丙"]),
            ],
        }
        (self.folder / "clues.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )
        np.savez(
            self.folder / "scores.npz",
            charset=np.array("甲乙丙"),
            line_ids=np.array(["proposed", "long", "gap"]),
            **{
                "0": np.array([[0, 1, 0], [0, 0, 0]]),
                "1": np.zeros((3, 3)),
                "2": np.zeros((1, 3)),
            },
        )
        self.args = [str(self.folder), "--out", str(self.out), "--model", str(self.model)]
        self.patch = patch.object(cli, "LocalTokens", StubTokens)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_cli_processes_clues_and_writes_audited_proposals(self):
        cli.main(
            self.args
            + [
                "--threads",
                "2",
                "--beam",
                "4",
                "--weight",
                "1",
                "--max-chars",
                "2",
                "--max-length",
                "2",
                "--chat",
            ]
        )
        proposals = json.loads((self.out / "proposals.json").read_text(encoding="utf-8"))
        audit = json.loads((self.out / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(proposals, {"proposed": ["甲乙", "乙乙"], "long": [], "gap": []})
        self.assertEqual(
            [line["reason"] for line in audit["lines"]],
            ["proposed", "length_limit", "no_complete_path"],
        )
        best = audit["lines"][0]["paths"][0]
        self.assertEqual(best["text"], "甲乙")
        self.assertEqual(best["token_ids"], [2])
        self.assertEqual(best["image_penalty"], 0)
        self.assertAlmostEqual(best["log_probability"], -0.2)
        self.assertAlmostEqual(best["total"], -0.2)
        self.assertEqual(audit["source_inputs"], {"image": "synthetic"})
        self.assertEqual(audit["model_files"], {"config.json": "stub-hash"})
        self.assertTrue(audit["chat"])
        self.assertEqual(
            (audit["beam"], audit["weight"], audit["max_chars"], audit["max_length"]),
            (4, 1, 2, 2),
        )
        for key, filename in [("clues", "clues.json"), ("scores", "scores.npz")]:
            self.assertEqual(
                audit[key], hashlib.sha256((self.folder / filename).read_bytes()).hexdigest()
            )

    def test_cli_refuses_nonempty_output(self):
        self.out.mkdir()
        marker = self.out / "existing"
        marker.write_text("keep")
        with self.assertRaises((ValueError, SystemExit)):
            cli.main(self.args)
        self.assertEqual(marker.read_text(), "keep")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["existing"])

    def test_cli_rejects_invalid_options_before_writing(self):
        for option, value in [
            ("--threads", "0"),
            ("--beam", "0"),
            ("--max-chars", "0"),
            ("--max-length", "-1"),
            ("--weight", "-1"),
            ("--weight", "nan"),
            ("--weight", "inf"),
        ]:
            with self.subTest(option=option, value=value):
                with self.assertRaises((ValueError, SystemExit)):
                    cli.main(self.args + [option, value])
                self.assertFalse(self.out.exists())


class LocalTokensTests(unittest.TestCase):
    def test_prompt_and_token_filtering_without_model_download(self):
        class Tokenizer:
            all_special_ids = [0]

            def __init__(self):
                self.prompts = []

            def encode(self, text, *, add_special_tokens):
                self.prompts.append((text, add_special_tokens))
                return [7]

            def __len__(self):
                return 3

            def batch_decode(self, ids, **kwargs):
                return ["special", "甲", "\ufffd"]

        class Engine:
            def __init__(self, model, batch, threads):
                self.tokenizer = Tokenizer()

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text("{}")
            with patch.object(cli, "LocalCausalScorer", Engine):
                for chat, prompt in [(False, "\n"), (True, "中文聊天记录：\n")]:
                    with self.subTest(chat=chat):
                        scorer = cli.LocalTokens(model, 2, chat=chat)
                        self.assertEqual(scorer.engine.tokenizer.prompts, [(prompt, False)])
                        self.assertEqual(scorer.start, [7])
                        self.assertEqual(scorer.decoded, ["", "甲", ""])
                        self.assertEqual(
                            scorer.model_files["config.json"], hashlib.sha256(b"{}").hexdigest()
                        )


if __name__ == "__main__":
    unittest.main()
