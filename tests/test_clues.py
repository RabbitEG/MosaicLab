import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from mosaiclab import clues
from mosaiclab.workflow import digest


class ClueMathTests(unittest.TestCase):
    def test_relative_finite_and_empty_rows(self):
        x = clues.relative([[3, 5, np.inf], [np.inf, np.inf, np.inf], [0, 2, 2]])
        np.testing.assert_array_equal(x[0], [0, 2, np.inf])
        self.assertTrue(np.isposinf(x[1]).all())
        np.testing.assert_array_equal(x[2], [0, 2, 2])
        self.assertEqual(clues.relative(np.empty((0, 3))).shape, (0, 3))

    def test_relative_rejects_bad_inputs(self):
        for matrix in ([1, 2], np.zeros((2, 0)), [[-1, 0]], [[0, np.nan]], [[-np.inf, 0]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                clues.relative(matrix)

    def test_combine_without_extra_and_invalid_scale(self):
        x = clues.combine([[5, 15, np.inf], [np.inf, np.inf, np.inf]], 10)
        np.testing.assert_allclose(x[0], [0, 0.5, np.inf])
        self.assertTrue(np.isinf(x[1]).all())
        for scale in (0, -1, math.inf, math.nan):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                clues.combine([[1, 2]], scale)

    def test_extra_weight_relative_inf_and_shape(self):
        raw = np.array([[0, 65, np.inf], [np.inf, np.inf, np.inf]])
        mixture = np.array([[20, 22, 20], [np.inf, np.inf, np.inf]])
        edge = np.array([[3, np.inf, 3], [np.inf, np.inf, np.inf]])
        actual = clues.combine(raw, 2, mixture, edge)
        self.assertAlmostEqual(actual[0, 0], 0)
        self.assertAlmostEqual(actual[0, 1], 0.3 * 0.5 + 1.1 * 2 + 0.22 * 12)
        self.assertTrue(np.isinf(actual[0, 2]))
        self.assertTrue(np.isinf(actual[1]).all())
        with self.assertRaisesRegex(ValueError, "维度"):
            clues.combine([[0, 1]], 1, [[1], [2]])
        with self.assertRaises(ValueError):
            clues.combine([[0, 1]], 1, [[-1, 2]])


class VocabularyTests(unittest.TestCase):
    def test_vocab_counts_filter_multiple_dictionaries_and_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.write_text(
                "\ufeff# comment\n甲\n甲乙\tcode\t8\n丙丁\t0\n甲乙丙丁甲\n甲外\n", encoding="utf-8"
            )
            b.write_text("甲乙\tbroken\n甲乙\n丙丁\t12\n乙丙丁\t4\n", encoding="utf-8")
            index = {c: i for i, c in enumerate("甲乙丙丁")}
            groups = clues.vocabulary([a, b], index, 3)
            self.assertEqual(dict(groups[2]), {"甲乙": 10, "丙丁": 13})
            self.assertEqual(dict(groups[3]), {"乙丙丁": 4})
            self.assertEqual(clues.vocabulary([], index, 4), {})

    def test_topic_overlaps_line_boundaries_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "topic"
            p.write_text("甲甲甲\n乙甲\n\n", encoding="utf-8")
            x = clues.topic_counts([p], 3)
            self.assertEqual(x["甲"], 4)
            self.assertEqual(x["甲甲"], 2)
            self.assertEqual(x["甲甲甲"], 1)
            self.assertEqual(x["甲乙"], 0)
            self.assertEqual(clues.topic_counts([], 3), {})

    def test_frequency_uniform_corpus_topic_and_invalid_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "corpus"
            p.write_text("甲甲乙\n", encoding="utf-8")
            chars = "甲乙丙"
            np.testing.assert_allclose(
                np.exp(clues.log_freq(chars, {}, corpus=p)), [3 / 6, 2 / 6, 1 / 6]
            )
            np.testing.assert_allclose(np.exp(clues.log_freq(chars, {})), [1 / 3] * 3)
            topic = {"乙": 7}
            from collections import Counter

            values = np.exp(clues.log_freq(chars, Counter(topic)))
            self.assertGreater(values[1], values[0])
            self.assertAlmostEqual(values.sum(), 1.6)
            with self.assertRaises(ValueError):
                clues.log_freq(chars, {}, corpus=p, legacy=p)
            fake = mock.Mock()
            fake.unigram.return_value = np.array([0.2, 0.3, 0.5])
            with mock.patch.object(clues.BigramLM, "from_legacy", return_value=fake) as loader:
                np.testing.assert_allclose(
                    np.exp(clues.log_freq(chars, {}, legacy=p)), [0.2, 0.3, 0.5]
                )
                loader.assert_called_once_with(chars, p)

    def test_term_blocks_and_cross_block_ranking_and_eligibility(self):
        index = {c: i for i, c in enumerate("甲乙丙丁")}
        from collections import Counter

        groups = {2: [("甲乙", 1), ("甲丙", 10), ("甲丁", 3), ("乙丙", 1)]}
        blocks = list(clues.term_blocks(groups, index, Counter({"甲丁": 4}), block_size=1))
        self.assertEqual(len(blocks), 4)
        self.assertEqual(blocks[0][2].tolist(), [[0, 1]])
        visual = np.zeros((3, 4))
        eligible = np.ones((3, 4), bool)
        eligible[1, 2] = False
        result = clues.span_clues([(visual, eligible)], blocks, 2)[0]
        first = next(v for v in result if v["position"] == 1 and v["length"] == 2)
        self.assertEqual(first["words"], ["甲丁", "甲乙"])
        self.assertGreater(first["scores"][0], first["scores"][1])
        self.assertNotIn("甲丙", first["words"])
        self.assertEqual(clues.span_clues([(visual, np.zeros_like(eligible))], blocks, 2), [[]])

    def test_ties_are_stable_across_blocks(self):
        index = {c: i for i, c in enumerate("甲乙丙丁")}
        from collections import Counter

        blocks = list(
            clues.term_blocks(
                {2: [("甲乙", 1), ("甲丙", 1), ("甲丁", 1)]}, index, Counter(), block_size=1
            )
        )
        result = clues.span_clues([(np.zeros((2, 4)), np.ones((2, 4), bool))], blocks, 2)[0]
        self.assertEqual(result[0]["words"], ["甲乙", "甲丙"])
        self.assertEqual(result[0]["count"], 3)
        self.assertTrue(result[0]["truncated"])
        for cutoff in (1, 3, 8):
            rows = clues.span_clues([(np.zeros((2, 4)), np.ones((2, 4), bool))], blocks, cutoff)[0]
            self.assertEqual(rows[0]["count"], 3)
            self.assertEqual(rows[0]["truncated"], cutoff < 3)
            self.assertEqual(len(rows[0]["words"]), min(3, cutoff))


class ClueIOTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.meta = {
            "mode": "samples",
            "charset": "甲乙丙丁",
            "job_sha256": "test-job",
            "lines": [{"id": "A", "count": 3}, {"id": "B", "count": 1}],
        }
        self.results = {
            "job_sha256": "test-job",
            "lines": [
                {"id": "A", "limit": 10, "scale": 10, "slots": [{}, {}, {}]},
                {"id": "B", "limit": 0, "scale": 10, "slots": [{}]},
            ],
        }
        self.arrays = {
            "0": np.array([[0, 10, 10.01, np.inf], [10, 0, np.inf, 10], [np.inf] * 4]),
            "1": np.array([[1, np.inf, 0, 0]]),
        }
        self.save()

    def save(self):
        (self.run / "evidence.json").write_text(
            json.dumps(self.meta, ensure_ascii=False), encoding="utf-8"
        )
        (self.run / "results.json").write_text(
            json.dumps(self.results, ensure_ascii=False), encoding="utf-8"
        )
        np.savez_compressed(self.run / "errors.npz", **self.arrays)

    def extra(self, key="mixture", charset="甲乙丙丁", ids=("A", "B")):
        path = self.root / key
        path.mkdir(exist_ok=True)
        meta = {
            "evidence_sha256": digest(self.run / "evidence.json"),
            "errors_sha256": digest(self.run / "errors.npz"),
        }
        (path / "provenance.json").write_text(json.dumps(meta), encoding="utf-8")
        np.savez_compressed(
            path / (key + ".npz"),
            **{
                "0": np.array([[3, 0, 4, 0], [1, 2, 0, 1], [np.inf] * 4]),
                "1": np.array([[0, 0, 2, 1]]),
            },
            charset=np.asarray(charset),
            line_ids=np.asarray(ids),
        )
        return path

    def test_end_to_end_boundary_empty_shortlist_and_outputs(self):
        dictionary = self.root / "dict"
        dictionary.write_text("甲甲\t5\n甲乙\t9\n乙丁\t3\n甲丙\t100\n", encoding="utf-8")
        out = self.root / "out"
        lines = clues.make_clues(
            self.run, out, dictionaries=[dictionary], shortlist=1, phrases=2, max_len=2
        )
        a, b = lines
        self.assertEqual(a["id"], "A")
        self.assertEqual(set(a["slots"][0]["chars"]), {"甲", "乙"})
        self.assertEqual(a["slots"][0]["count"], 2)
        self.assertEqual(a["slots"][0]["shortlist"], "甲")
        self.assertEqual(a["slots"][0]["errors"], [0, 10])
        self.assertEqual(a["slots"][2]["chars"], "")
        self.assertEqual(a["slots"][2]["count"], 0)
        self.assertEqual(b["slots"][0]["chars"], "丙丁")
        self.assertEqual(b["slots"][0]["errors"], [0, 0])
        self.assertEqual(b["spans"], [])
        span = next(x for x in a["spans"] if x["position"] == 1)
        self.assertEqual(span["words"], ["甲乙", "甲甲"])
        self.assertNotIn("甲丙", span["words"])
        packed = np.load(out / "scores.npz", allow_pickle=False)
        self.assertEqual(packed["charset"].item(), "甲乙丙丁")
        self.assertEqual(packed["line_ids"].tolist(), ["A", "B"])
        self.assertEqual(packed["0"].shape, (3, 4))
        self.assertTrue(np.isinf(packed["0"][2]).all())
        summary = (out / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("∅", summary)
        record = json.loads((out / "clues.json").read_text())
        self.assertEqual(record["inputs"]["dictionary"], [digest(dictionary)])
        self.assertEqual(record["inputs"]["errors.npz"], digest(self.run / "errors.npz"))
        self.assertEqual(record["lines"], lines)
        with self.assertRaises(ValueError):
            clues.make_clues(self.run, out)

    def test_extra_hash_charset_and_order_checks(self):
        path = self.extra()
        values, checksum = clues.extra_scores(path, "mixture", self.run, self.meta)
        self.assertEqual(checksum, digest(path / "mixture.npz"))
        self.assertEqual(values[0].shape, (3, 4))
        self.extra(charset="乙甲丙丁")
        with self.assertRaisesRegex(ValueError, "字表"):
            clues.extra_scores(path, "mixture", self.run, self.meta)
        self.extra(ids=("B", "A"))
        with self.assertRaisesRegex(ValueError, "行号"):
            clues.extra_scores(path, "mixture", self.run, self.meta)
        self.extra()
        record = json.loads((path / "provenance.json").read_text())
        record["errors_sha256"] = "bad"
        (path / "provenance.json").write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "不匹配"):
            clues.extra_scores(path, "mixture", self.run, self.meta)
        record["errors_sha256"] = digest(self.run / "errors.npz")
        record["evidence_sha256"] = "bad"
        (path / "provenance.json").write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "不匹配"):
            clues.extra_scores(path, "mixture", self.run, self.meta)

    def test_extra_changes_order_but_not_raw_eligibility(self):
        path = self.extra()
        out = self.root / "extra-out"
        lines = clues.make_clues(self.run, out, mixture=path)
        self.assertEqual(lines[0]["slots"][0]["chars"], "乙甲")
        self.assertEqual(lines[0]["slots"][0]["errors"], [10, 0])
        self.assertNotIn("丙", lines[0]["slots"][0]["chars"])
        info = json.loads((out / "clues.json").read_text())
        self.assertEqual(info["inputs"]["mixture"], digest(path / "mixture.npz"))
        self.meta["mode"] = "point"
        self.save()
        with self.assertRaisesRegex(ValueError, "samples"):
            clues.make_clues(self.run, self.root / "bad-mode", mixture=path)

    def test_both_extra_models_and_inconsistent_shape(self):
        mix = self.extra("mixture")
        edge = self.extra("edges")
        out = self.root / "both"
        lines = clues.make_clues(self.run, out, mixture=mix, edges=edge)
        self.assertEqual(lines[0]["slots"][0]["chars"], "乙甲")
        record = json.loads((out / "clues.json").read_text())
        self.assertEqual(record["inputs"]["mixture"], digest(mix / "mixture.npz"))
        self.assertEqual(record["inputs"]["edges"], digest(edge / "edges.npz"))
        np.savez_compressed(
            edge / "edges.npz",
            **{"0": np.zeros((3, 3)), "1": np.zeros((1, 4))},
            charset=np.asarray(self.meta["charset"]),
            line_ids=np.asarray(["A", "B"]),
        )
        with self.assertRaisesRegex(ValueError, "维度"):
            clues.make_clues(self.run, self.root / "bad-extra", edges=edge)

    def test_topic_frequency_reranks_without_changing_candidate_count(self):
        self.arrays["0"][0] = [0, 0, np.inf, np.inf]
        self.save()
        topic = self.root / "topic"
        topic.write_text("乙乙乙乙\n", encoding="utf-8")
        lines = clues.make_clues(self.run, self.root / "topic-out", topic=[topic])
        self.assertEqual(lines[0]["slots"][0]["chars"], "乙甲")
        self.assertEqual(lines[0]["slots"][0]["count"], 2)
        data = json.loads((self.root / "topic-out" / "clues.json").read_text())
        self.assertEqual(data["inputs"]["topic"], [digest(topic)])

    def test_duplicate_charset_and_line_ids_rejected(self):
        self.meta["charset"] = "甲甲丙丁"
        self.save()
        with self.assertRaisesRegex(ValueError, "字表"):
            clues.make_clues(self.run, self.root / "bad-charset")
        self.meta["charset"] = "甲乙丙丁"
        self.meta["lines"][1]["id"] = "A"
        self.results["lines"][1]["id"] = "A"
        self.save()
        with self.assertRaisesRegex(ValueError, "行号"):
            clues.make_clues(self.run, self.root / "bad-duplicate")

    def test_nonfinite_limits_rejected(self):
        for limit in (float("nan"), float("inf")):
            with self.subTest(limit=limit):
                self.results["lines"][0]["limit"] = limit
                self.save()
                with self.assertRaisesRegex(ValueError, "门槛"):
                    clues.make_clues(self.run, self.root / "bad-nonfinite")

    def test_invalid_parameters_and_mismatched_run(self):
        for kwargs in ({"shortlist": 0}, {"phrases": 0}, {"max_len": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                clues.make_clues(self.run, self.root / "out", **kwargs)
        self.results["job_sha256"] = "different"
        self.save()
        with self.assertRaisesRegex(ValueError, "不一致"):
            clues.make_clues(self.run, self.root / "bad-job")
        self.results["job_sha256"] = "test-job"
        self.results["lines"][0]["id"] = "B"
        self.save()
        with self.assertRaisesRegex(ValueError, "行号"):
            clues.make_clues(self.run, self.root / "bad-id")
        self.results["lines"][0]["id"] = "A"
        self.results["lines"][0]["slots"].pop()
        self.save()
        with self.assertRaisesRegex(ValueError, "字数"):
            clues.make_clues(self.run, self.root / "bad-length")
        self.results["lines"][0]["slots"].append({})
        self.results["lines"][0]["limit"] = -1
        self.save()
        with self.assertRaisesRegex(ValueError, "门槛"):
            clues.make_clues(self.run, self.root / "bad-limit")
        self.results["lines"][0]["limit"] = 0
        self.results["lines"][0]["scale"] = 0
        self.save()
        with self.assertRaisesRegex(ValueError, "scale"):
            clues.make_clues(self.run, self.root / "bad-scale")


if __name__ == "__main__":
    unittest.main()
