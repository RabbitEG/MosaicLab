import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rerank_local.py"
spec = importlib.util.spec_from_file_location("rerank_local", SCRIPT)
rerank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rerank)


class Ranking(unittest.TestCase):
    def test_emoji_replaces_placeholder_before_ranking(self):
        spans = [
            dict(position=1, matches=[dict(character="☆", error=1), dict(character="★", error=1.1)])
        ]
        rows = rerank.include_symbols(
            [dict(text="看X", cost=5), dict(text="看Y", cost=3)], spans, 4
        )
        self.assertEqual([r["text"] for r in rows], ["看☆", "看★"])
        self.assertEqual(rows[0]["cost"], 3)
        self.assertAlmostEqual(rows[1]["cost"], 4)

    def test_optional_latin_boundary_cost(self):
        self.assertEqual(rerank.latin_boundaries("中文"), 0)
        self.assertEqual(rerank.latin_boundaries("aB#测试c"), 2)
        candidates = [dict(text="甲A乙", cost=1), dict(text="甲AB", cost=2)]
        base = rerank.rerank_candidates(candidates, [-4, -4], 0)
        self.assertEqual(base[0]["text"], "甲A乙")
        adjusted = rerank.rerank_candidates(candidates, [-4, -4], 0, 2)
        self.assertEqual(adjusted[0]["text"], "甲AB")
        self.assertEqual(adjusted[0]["boundary_cost"], 2)
        with self.assertRaises(ValueError):
            rerank.rerank_candidates(candidates, [-4, -4], 0, -1)

    def test_shared_prefix(self):
        self.assertEqual(rerank.shared_prefix_length([[1, 2, 3], [1, 2, 4]]), 2)
        self.assertEqual(rerank.shared_prefix_length([[1, 2], [1, 2, 4]]), 2)
        self.assertEqual(rerank.shared_prefix_length([[2, 3], [1, 2]]), 0)
        with self.assertRaises(ValueError):
            rerank.shared_prefix_length([[], [1]])

    def test_combines_scores_and_preserves_stable_ties(self):
        candidates = [
            {"text": "甲", "cost": 1},
            {"text": "乙", "cost": 2},
            {"text": "丙", "cost": 2},
        ]
        ranked = rerank.rerank_candidates(candidates, [-4, 0, 0], 0.5)
        self.assertEqual([x["text"] for x in ranked], ["乙", "丙", "甲"])
        self.assertEqual(ranked[0]["joint_rank"], 2)
        self.assertEqual(ranked[0]["language_delta"], 4)
        with self.assertRaises(ValueError):
            rerank.rerank_candidates(candidates, [float("nan")] * 3, 1)
        with self.assertRaises(ValueError):
            rerank.rerank_candidates(candidates, [1], 1)

    def test_context_uses_original_choice_and_empty_clears_context(self):
        seen = []

        def scorer(sentences, context):
            seen.append((sentences, context))
            return list(range(len(sentences)))

        lines = [
            {"id": "1", "candidates": [{"text": "上下文", "cost": 1}, {"text": "胜者", "cost": 0}]},
            {"id": "2", "candidates": [{"text": "下一句", "cost": 1}]},
            {"id": "3", "candidates": []},
            {"id": "4", "candidates": [{"text": "末句", "cost": 1}]},
        ]
        result, details = rerank.process_lines(lines, scorer, top=2, alpha=1, context_chars=2)
        self.assertEqual(result["1"], "胜者")
        self.assertEqual(result["3"], "")
        self.assertEqual(seen[1][1], "下文")
        self.assertEqual(seen[2][1], "")
        self.assertEqual(details[2]["candidates"], [])
        with self.assertRaises(ValueError):
            rerank.process_lines(lines + lines[:1], scorer, 2, 1, 2)

    def test_cli_writes_compatible_json_and_refuses_reuse(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            model = root / "model"
            model.mkdir()
            joint = root / "joint.json"
            joint.write_text(
                json.dumps(
                    {
                        "lines": [
                            {
                                "id": "a",
                                "candidates": [
                                    {"text": "天晴", "cost": 3},
                                    {"text": "天清", "cost": 2},
                                ],
                            }
                        ]
                    }
                )
            )
            output = root / "out"

            class FakeScorer:
                torch_version = "test"
                transformers_version = "test"

                def __init__(self, *args):
                    pass

                def __call__(self, sentences, context):
                    return [0, 10]

            args = [str(joint), "--model", str(model), "--out", str(output)]
            with (
                patch.object(rerank, "LocalCausalScorer", FakeScorer),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rerank.main(args)
                self.assertEqual(
                    json.loads((output / "prediction.json").read_text()), {"a": "天清"}
                )
                detail = json.loads((output / "rerank.json").read_text())
                self.assertEqual(detail["lines"][0]["candidates"][0]["joint_rank"], 2)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rerank.main(args)


if __name__ == "__main__":
    unittest.main()
