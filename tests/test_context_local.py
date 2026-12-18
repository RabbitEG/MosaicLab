import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaiclab.workflow import digest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "context_local.py"
spec = importlib.util.spec_from_file_location("context_local_tested", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class ConsensusTests(unittest.TestCase):
    def test_two_thirds_and_median_threshold_are_inclusive(self):
        history = [[[(0, "丙", 1.0)], [(0, "丙", 3.0)], []]]
        text, changes = cli.consensus(history, "甲乙", margin=2.0)
        self.assertEqual(text, "丙乙")
        self.assertEqual(len(changes), 1)
        self.assertIsInstance(changes[0], dict)

    def test_no_consensus_with_one_vote_or_low_median(self):
        for history in [
            [[[(0, "丙", 10)], [], []]],
            [[[(0, "丙", 1.0)], [(0, "丙", 2.9)], []]],
        ]:
            with self.subTest(history=history):
                text, changes = cli.consensus(history, "甲乙", margin=2.0)
                self.assertEqual(text, "甲乙")
                self.assertEqual(changes, [])

    def test_competing_characters_do_not_pool_their_votes(self):
        history = [[[(0, "丙", 4)], [(0, "丁", 4)], [(0, "丙", 4)], [(0, "丁", 4)]]]
        text, changes = cli.consensus(history, "甲", margin=2.0)
        self.assertEqual(text, "甲")
        self.assertEqual(changes, [])

    def test_all_settings_count_across_rounds_and_positions_are_independent(self):
        history = [
            [[(0, "丙", 2.0), (1, "丁", 4.0)]],
            [[(0, "丙", 4.0)], [(0, "丙", 3.0), (1, "丁", 4.0)], []],
        ]
        text, changes = cli.consensus(history, "甲乙", margin=2.0)
        self.assertEqual(text, "丙乙")
        self.assertEqual(len(changes), 1)

    def test_empty_history_and_empty_votes_keep_original(self):
        for history in ([], [[[], []]]):
            with self.subTest(history=history):
                self.assertEqual(cli.consensus(history, "甲乙"), ("甲乙", []))

    def test_unchanged_phrase_on_another_line_only(self):
        rows = [dict(id="a", slots=[{}] * 3), dict(id="b", slots=[{}] * 3)]
        original = "甲乙丙甲乙丙"
        changes = [dict(index=1), dict(index=4)]
        text, kept, blocked = cli.protect_repetitions(rows, original, "甲丁丙甲乙丙", changes[:1])
        self.assertEqual((text, kept, blocked), (original, [], changes[:1]))
        text, kept, blocked = cli.protect_repetitions(rows, original, "甲丁丙甲丁丙", changes)
        self.assertEqual((text, kept, blocked), ("甲丁丙甲丁丙", changes, []))
        text, kept, blocked = cli.protect_repetitions(
            [dict(id="one", slots=[{}] * 6)], original, "甲丁丙甲乙丙", changes[:1]
        )
        self.assertEqual((text, kept, blocked), ("甲丁丙甲乙丙", changes[:1], []))

    def test_invalid_votes_and_margin(self):
        for vote in [(-1, "丙", 2), (2, "丙", 2), (0, "丙丁", 2), (0, "丙", float("nan"))]:
            with self.subTest(vote=vote), self.assertRaises(ValueError):
                cli.consensus([[[vote]]], "甲乙")
        with self.assertRaises(ValueError):
            cli.consensus([[[(0, "丙", 2), (0, "丁", 3)]]], "甲乙")
        for margin in (-1, float("inf"), float("nan")):
            with self.subTest(margin=margin), self.assertRaises(ValueError):
                cli.consensus([], "甲", margin=margin)


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.text = "甲1月【乙】？X丙"
        self.chars = "甲乙丙丁月【】？1X"
        self.vocab = {
            c: i for i, c in enumerate("[CLS] [SEP] [UNK] 甲 乙 丙 丁 月 【 】 ？ 。".split())
        }
        self.rows = [{"id": "line", "slots": [{"chars": "乙"} for _ in self.text]}]
        self.matrix = np.tile(np.arange(len(self.chars), dtype=float), (len(self.text), 1))
        self.pred = {"line": self.text}

    def prepare(self, **kwargs):
        return cli.prepare(
            self.rows,
            self.chars,
            [self.matrix],
            self.pred,
            kwargs.get("schedule", True),
            kwargs.get("samples", False),
            self.vocab,
            kwargs.get("review_limit"),
        )

    def test_protects_dates_delimiters_digits_and_unknowns(self):
        raw, alphabet, seq, locations, active, costs = self.prepare()
        self.assertEqual(raw, self.text)
        self.assertEqual(active, [0, 4, 6, 8])
        self.assertEqual(locations, [1, 5, 7, 9])
        self.assertEqual(seq[8], self.vocab["[UNK]"])
        self.assertEqual(costs.shape, (4, len(alphabet)))
        # Eligible candidate and original remain available; other candidates are excluded.
        self.assertTrue(np.isfinite(costs[0, alphabet.index("甲")]))
        self.assertTrue(np.isfinite(costs[0, alphabet.index("乙")]))
        self.assertTrue(np.isinf(costs[0, alphabet.index("丙")]))
        self.assertTrue(np.isfinite(costs[2, alphabet.index("？")]))
        self.assertNotIn(6, self.prepare(schedule=False)[4])

    def test_review_limit_and_original_null_hypothesis(self):
        _, alphabet, _, _, active, costs = self.prepare(review_limit=2)
        self.assertEqual(active, [0, 4, 6, 8])
        self.assertTrue(np.isfinite(costs[0, alphabet.index("丙")]))
        self.assertTrue(np.isinf(costs[0, alphabet.index("丁")]))
        self.assertTrue(np.isfinite(costs[2, alphabet.index("？")]))
        self.matrix[0, self.chars.index("甲")] = np.inf
        self.assertNotIn(0, self.prepare(review_limit=2)[4])
        for limit in (0, -1, 101, float("nan"), float("inf")):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.prepare(review_limit=limit)
        with self.assertRaises(ValueError):
            self.prepare(samples=True, review_limit=2)


class LoadInputsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, path, data):
        path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path

    def build(self, route):
        job = self.write("job.json", {"mode": route})
        self.write("recipe.json", {"route": route, "job_sha256": digest(job)})
        prediction = self.write("reading/prediction.json", {"line": "甲乙"})
        self.write(
            "reading/pipeline.json",
            {
                "job_sha256": digest(job),
                "final": "chosen",
                "stages": [{"name": "chosen", "sha256": digest(prediction)}],
            },
        )
        source = "reading/fixed" if route == "samples" else "reading/substitute"
        inputs = {"dictionary": [], "topic": []}
        if route == "samples":
            self.write(f"{source}/evidence.json", {"job_sha256": digest(job)})
            self.write(f"{source}/results.json", {})
            (self.root / source / "errors.npz").write_bytes(b"errors")
            names = ("evidence.json", "results.json", "errors.npz")
        else:
            joint = self.write(
                "reading/joint/joint.json",
                {"job_sha256": digest(job), "width_first": {"schedule": True}},
            )
            self.write(f"{source}/substitutions.json", {"joint_sha256": digest(joint)})
            (self.root / source / "deltas.npz").write_bytes(b"deltas")
            names = ("substitutions.json", "deltas.npz")
        inputs.update({name: digest(self.root / source / name) for name in names})
        packet = self.root / "clues"
        packet.mkdir(exist_ok=True)
        np.savez(
            packet / "scores.npz",
            charset=np.array("甲乙丙"),
            line_ids=np.array(["line"]),
            **{"0": np.array([[0, 1, 2], [2, 0, 1]])},
        )
        self.write(
            "clues/clues.json",
            {
                "inputs": inputs,
                "scores_sha256": digest(packet / "scores.npz"),
                "lines": [
                    {
                        "id": "line",
                        "limit": 2,
                        "slots": [
                            {"position": 1, "count": 2, "chars": "甲乙", "errors": [0, 1]},
                            {"position": 2, "count": 2, "chars": "乙丙", "errors": [0, 1]},
                        ],
                        "spans": [],
                    }
                ],
            },
        )

    def test_valid_point_and_samples(self):
        for route in ("point", "samples"):
            with self.subTest(route=route):
                self.build(route)
                rows, chars, matrices, pred, schedule, samples, hashes = cli.load_inputs(self.root)
                self.assertEqual([row["id"] for row in rows], ["line"])
                self.assertEqual(chars, "甲乙丙")
                np.testing.assert_array_equal(matrices[0], [[0, 1, 2], [2, 0, 1]])
                self.assertEqual(pred, {"line": "甲乙"})
                self.assertEqual(schedule, route == "point")
                self.assertEqual(samples, route == "samples")
                self.assertEqual(hashes["clues/clues.json"], digest(self.root / "clues/clues.json"))
                self.assertEqual(hashes["job.json"], digest(self.root / "job.json"))

    def test_modified_files_are_rejected(self):
        for route, filename in [
            ("point", "job.json"),
            ("point", "reading/prediction.json"),
            ("point", "reading/substitute/substitutions.json"),
            ("point", "reading/substitute/deltas.npz"),
            ("point", "reading/joint/joint.json"),
            ("point", "clues/scores.npz"),
            ("samples", "reading/fixed/evidence.json"),
            ("samples", "reading/fixed/errors.npz"),
            ("samples", "reading/fixed/results.json"),
        ]:
            with self.subTest(route=route, filename=filename):
                self.build(route)
                with (self.root / filename).open("ab") as file:
                    file.write(b"modified")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    cli.load_inputs(self.root)

    def test_rejects_hint_inputs_and_unsupported_route(self):
        self.build("point")
        path = self.root / "clues/clues.json"
        for key in ("dictionary", "topic"):
            data = json.loads(path.read_text(encoding="utf-8"))
            data["inputs"][key] = ["hint-hash"]
            self.write("clues/clues.json", data)
            with self.subTest(key=key), self.assertRaises(ValueError):
                cli.load_inputs(self.root)
            data["inputs"][key] = []
            self.write("clues/clues.json", data)
        recipe = json.loads((self.root / "recipe.json").read_text())
        recipe["route"] = "coarse"
        self.write("recipe.json", recipe)
        with self.assertRaises(ValueError):
            cli.load_inputs(self.root)

    def test_predictions_must_match_line_ids_and_lengths(self):
        self.build("point")
        for prediction in ({"other": "甲乙"}, {"line": "甲"}, {"line": 12}):
            with self.subTest(prediction=prediction):
                path = self.write("reading/prediction.json", prediction)
                manifest = json.loads((self.root / "reading/pipeline.json").read_text())
                manifest["stages"][-1]["sha256"] = digest(path)
                self.write("reading/pipeline.json", manifest)
                with self.assertRaisesRegex(ValueError, "prediction"):
                    cli.load_inputs(self.root)

    def test_bound_recipe_detects_reordered_table(self):
        self.build("point")
        recipe = json.loads((self.root / "recipe.json").read_text())
        packet = self.root / "clues/clues.json"
        recipe["clues_sha256"] = digest(packet)
        self.write("recipe.json", recipe)
        cli.load_inputs(self.root)
        packet.write_text(packet.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            cli.load_inputs(self.root)

    def test_samples_mixture_hash_when_present(self):
        self.build("samples")
        mixture = self.root / "mixture/mixture.npz"
        mixture.parent.mkdir()
        mixture.write_bytes(b"mixture")
        path = self.root / "clues/clues.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        info["inputs"]["mixture"] = digest(mixture)
        self.write("clues/clues.json", info)
        *_, hashes = cli.load_inputs(self.root)
        self.assertEqual(hashes["mixture/mixture.npz"], digest(mixture))
        mixture.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            cli.load_inputs(self.root)


if __name__ == "__main__":
    unittest.main()
