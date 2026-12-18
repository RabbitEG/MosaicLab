import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from mosaiclab.workflow import alphabet

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "single_image.py"
spec = importlib.util.spec_from_file_location("single_image_tested", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def fake_clues(run, out, **kwargs):
    out.mkdir()
    (out / "clues.json").write_text("{}")


class SingleImageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        Image.new("RGB", (32, 16), "white").save(self.root / "image.png")
        (self.root / "font.ttf").write_bytes(b"font")
        self.source = self.root / "source.json"
        self.out = self.root / "out"
        self.job = {
            "mode": "mean",
            "image": "image.png",
            "font": "font.ttf",
            "size": 12,
            "grid": {"step": 4, "origin": [0, 0]},
            "joint": {"advance": 15, "frequency_weight": 9},
            "charset": "CUSTOM_SECRET",
            "charset_file": "missing.txt",
            "wordlist": "missing-words.txt",
            "topic": "a hint",
            "proposal": "answer",
            "lines": [
                {
                    "id": "one",
                    "box": [0, 0, 20, 10],
                    "count": 2,
                    "joint": {"frequency_weight": 7, "advance": 13},
                    "words": ["hint"],
                    "text": "answer",
                }
            ],
        }

    def save(self):
        self.source.write_text(json.dumps(self.job, ensure_ascii=False), encoding="utf-8")

    def test_routes_and_fixed_alphabets_ignore_hint_fields(self):
        fixed = alphabet({}, self.root)
        for mode, advance, route in [
            ("samples", 15, "samples"),
            ("point", 15, "point"),
            ("mean", 15, "coarse"),
            ("mean", 16, "fine"),
        ]:
            with self.subTest(mode=mode, advance=advance):
                self.job["mode"] = mode
                self.job["joint"]["advance"] = advance
                self.save()
                before = self.source.read_bytes()
                result, actual_route = cli.prepare(self.source, has_corpus=False)
                self.assertEqual(actual_route, route)
                self.assertEqual(
                    result["charset"], fixed + ("" if mode == "samples" else cli.MIXED)
                )
                self.assertEqual(result["image"], str((self.root / "image.png").resolve()))
                self.assertEqual(result["font"], str((self.root / "font.ttf").resolve()))
                self.assertEqual(self.source.read_bytes(), before)
                self.assertNotIn("charset_file", result)
                self.assertNotIn("wordlist", result)
                self.assertNotIn("topic", result)
                self.assertNotIn("proposal", result)
                self.assertNotIn("words", result["lines"][0])
                self.assertNotIn("text", result["lines"][0])
                self.assertNotIn("frequency_weight", result["joint"])
                self.assertNotIn("frequency_weight", result["lines"][0]["joint"])

    def test_point_corpus_policy_and_width_override(self):
        self.job["mode"] = "point"
        self.job["width_first"] = {"half_end": True, "latin": False, "schedule": False}
        self.save()
        prepared, route = cli.prepare(self.source, has_corpus=True)
        self.assertEqual(route, "point")
        self.assertEqual(prepared["joint"]["frequency_weight"], 0.35)
        self.assertEqual(
            prepared["width_first"],
            {
                "schedule": "auto",
                "latin": True,
                "latin_tail": 3.1,
                "symbols": False,
                "half_end": True,
            },
        )
        self.assertNotIn("frequency_weight", prepared["lines"][0]["joint"])

    def test_auto_grid_checks_confidence(self):
        self.job["grid"] = "auto"
        self.save()
        with patch.object(cli, "find_grid", return_value={"step": 4, "confidence": 0.29}):
            with self.assertRaisesRegex(ValueError, "网格"):
                cli.prepare(self.source, has_corpus=False)
        with patch.object(cli, "find_grid", return_value={"step": 4, "confidence": 0.3}):
            prepared, route = cli.prepare(self.source, has_corpus=False)
        self.assertEqual(route, "coarse")
        self.assertEqual(prepared["grid"]["confidence"], 0.3)

    def test_cli_routes_model_flags_and_emits_recipe(self):
        for mode, advance, route in [
            ("samples", 15, "samples"),
            ("point", 15, "point"),
            ("mean", 15, "coarse"),
            ("mean", 16, "fine"),
        ]:
            with self.subTest(route=route):
                self.job["mode"] = mode
                self.job["joint"]["advance"] = advance
                self.save()
                out = self.root / route
                corpus = self.root / "corpus.txt"
                corpus.write_text("corpus")
                with (
                    patch.object(cli.pipeline, "main") as pipeline,
                    patch.object(cli.point_mixture, "main") as mixture,
                    patch.object(cli, "make_clues", side_effect=fake_clues) as clues,
                ):
                    cli.main(
                        [
                            str(self.source),
                            "--out",
                            str(out),
                            "--corpus",
                            str(corpus),
                            "--bert",
                            "bert-model",
                            "--causal",
                            "causal-model",
                            "--model-python",
                            "python-model",
                        ]
                    )
                recipe = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
                flags = pipeline.call_args.args[0]
                self.assertEqual(recipe["route"], route)
                self.assertEqual(recipe["clues_sha256"], hashlib.sha256(b"{}").hexdigest())
                self.assertEqual(recipe["pipeline_args"], flags)
                self.assertEqual(
                    recipe["source_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest()
                )
                self.assertEqual(
                    recipe["job_sha256"],
                    hashlib.sha256((out / "job.json").read_bytes()).hexdigest(),
                )
                self.assertEqual(recipe["corpus_sha256"], hashlib.sha256(b"corpus").hexdigest())
                self.assertEqual("--bert" in flags, route != "samples")
                self.assertEqual("--refine-notices" in flags, route == "point")
                self.assertEqual("--context-check" in flags, route == "coarse")
                self.assertEqual("--causal" in flags, route == "coarse")
                self.assertEqual("--latin-penalty" in flags, route == "coarse")
                self.assertNotIn("--wordlist", flags)
                self.assertNotIn("--proposal", flags)
                self.assertEqual(mixture.called, route == "samples")
                expected_run = out / "reading" / ("fixed" if route == "samples" else "substitute")
                clues.assert_called_once_with(
                    expected_run,
                    out / "clues",
                    mixture=out / "mixture" if route == "samples" else None,
                    corpus=corpus,
                    legacy=None,
                )

    def test_invalid_mode_and_nonempty_output(self):
        self.job["mode"] = "other"
        self.save()
        with self.assertRaises(ValueError):
            cli.prepare(self.source, has_corpus=False)
        self.job["mode"] = "samples"
        self.save()
        self.out.mkdir()
        marker = self.out / "keep"
        marker.write_text("unchanged")
        with patch.object(cli.pipeline, "main") as pipeline:
            with self.assertRaises(ValueError):
                cli.main([str(self.source), "--out", str(self.out)])
            pipeline.assert_not_called()
        self.assertEqual(marker.read_text(), "unchanged")

    def test_legacy_corpus_forwarding_and_rejection_of_hint_options(self):
        self.job["mode"] = "point"
        self.save()
        legacy = self.root / "legacy.txt"
        legacy.write_text("legacy")
        with (
            patch.object(cli.pipeline, "main") as pipeline,
            patch.object(cli, "make_clues", side_effect=fake_clues) as clues,
        ):
            cli.main([str(self.source), "--out", str(self.out), "--legacy-lm", str(legacy)])
        flags = pipeline.call_args.args[0]
        self.assertIn("--legacy-lm", flags)
        self.assertNotIn("--corpus", flags)
        self.assertEqual(clues.call_args.kwargs["legacy"], legacy)
        self.assertIsNone(clues.call_args.kwargs["corpus"])
        prepared = json.loads((self.out / "job.json").read_text(encoding="utf-8"))
        self.assertEqual(prepared["joint"]["frequency_weight"], 0.35)
        for option in ("--wordlist", "--topic", "--proposal"):
            with self.subTest(option=option), self.assertRaises(SystemExit):
                cli.main([str(self.source), "--out", str(self.root / "other"), option, "hint"])


if __name__ == "__main__":
    unittest.main()
