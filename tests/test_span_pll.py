import importlib.util
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "span_pll_tested", Path(__file__).resolve().parents[1] / "scripts" / "span_pll.py"
)
pll = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pll)


class SpanTests(unittest.TestCase):
    def setUp(self):
        self.vocab = {"[CLS]": 1, "[SEP]": 2, "[MASK]": 3, "a": 4, "b": 5, "c": 6}
        self.data = dict(text="abac", seq=np.array([4, 5, 2, 4, 6]), off=np.array([0, 1, 3, 4]))
        self.items = [dict(i=0, old="ab", new="bc"), dict(i=2, old="ac", new="ba")]

    def test_queries_keep_neighbors_and_use_both_contexts(self):
        lookup, wanted, jobs = pll.queries(self.vocab, self.data, self.items)
        self.assertEqual([e[0] for e in jobs[0]], [0, 1, 2, 3])
        self.assertEqual([e[0] for e in jobs[1]], [-2, -1, 0, 1])
        for query_id, target in [*jobs[0][0][1:], *jobs[0][1][1:]]:
            seq, pos = lookup[query_id]
            self.assertEqual(seq[pos], self.vocab["[MASK]"])
            self.assertIn(target, wanted[query_id])
        original_id, original_target = jobs[0][0][1]
        modified_id, modified_target = jobs[0][0][2]
        self.assertEqual((original_target, modified_target), (4, 5))
        self.assertEqual(lookup[original_id][0][2], 5)
        self.assertEqual(lookup[modified_id][0][2], 6)

    def test_duplicate_queries_share_context_and_preserve_item_order(self):
        lookup, wanted, jobs = pll.queries(self.vocab, self.data, self.items * 2)
        self.assertEqual(jobs[:2], jobs[2:])
        values = {(i, t): i + t / 7 for i, tokens in enumerate(wanted) for t in tokens}
        answer = pll.assemble(jobs, values)
        self.assertEqual(answer[:2], answer[2:])
        pos, orig, new = jobs[0][0]
        self.assertEqual(
            answer[0][0], [pos, float(np.float16(values[orig])), float(np.float16(values[new]))]
        )
        self.assertLess(len(lookup), sum(map(len, jobs)) * 2)

    def test_rejects_invalid_edits_or_geometry(self):
        for candidate in [
            dict(i=1, old="ba", new="bc"),
            dict(i=0, old="xx", new="bc"),
            dict(i=0, old="ab", new="b"),
            dict(i=0, old="ab", new="xz"),
            dict(i=True, old="a", new="b"),
        ]:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                pll.queries(self.vocab, self.data, [candidate])
        with self.assertRaises(ValueError):
            pll.queries(self.vocab, dict(self.data, off=np.array([0, 1, 1, 4])), self.items)
        with self.assertRaises(ValueError):
            pll.queries(self.vocab, self.data, [])


if __name__ == "__main__":
    unittest.main()
