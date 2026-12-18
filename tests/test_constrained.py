import itertools
import unittest
from unittest.mock import Mock

import numpy as np

from mosaiclab.constrained import AlphabetTokens, decode, restricted_cost


class ConstrainedTests(unittest.TestCase):
    def test_available_groups_filter_and_sum_multichar_penalties(self):
        tokens = AlphabetTokens("ab", ["", "a", "ab", "bb", "ac", "aba"], max_chars=2)
        cost = np.array([[1, 2], [3, np.inf]])
        groups = list(tokens.available(cost, 0))
        self.assertEqual([width for width, _, _ in groups], [1])
        np.testing.assert_array_equal(groups[0][1], [1])
        np.testing.assert_array_equal(groups[0][2], [1])
        cost[1, 1] = 4
        groups = list(tokens.available(cost, 0))
        np.testing.assert_array_equal(groups[1][1], [2, 3])
        np.testing.assert_array_equal(groups[1][2], [5, 6])
        self.assertEqual([x[0] for x in tokens.available(cost, 1)], [1])

    def test_competing_lengths_reach_same_end_and_deduplicate_text(self):
        tokens = AlphabetTokens("ab", ["a", "b", "ab", "ab"])

        def scores(prefixes, ids):
            values = [-0.4, -0.5, -0.2, -0.3]
            return [[values[i] for i in ids] for _ in prefixes]

        result = decode([[0, np.inf], [np.inf, 0]], tokens, scores)
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0].text, result[0].tokens), ("ab", (2,)))
        self.assertAlmostEqual(result[0].language, -0.2)
        self.assertEqual(result[0].visual, 0)

    def test_ties_are_stable_and_ordered_by_token_tuple(self):
        tokens = AlphabetTokens("ab", ["a", "a", "b"])

        def scores(prefixes, ids):
            return np.full((len(prefixes), len(ids)), -1.0)

        result = decode([[0, 0]], tokens, scores, beam=3)
        self.assertEqual([(p.text, p.tokens) for p in result], [("a", (0,)), ("b", (2,))])

    def test_visual_weight_changes_ranking_but_not_legality(self):
        tokens = AlphabetTokens("ab", ["a", "b"])

        def scores(prefixes, ids):
            return [[[-0.1, -1.0][i] for i in ids] for _ in prefixes]

        cost = restricted_cost({"slots": [{"chars": "ab"}]}, "ab", [[2, 0]])
        self.assertEqual(decode(cost, tokens, scores, weight=0)[0].text, "a")
        self.assertEqual(decode(cost, tokens, scores, weight=1)[0].text, "b")
        cost = restricted_cost({"slots": [{"chars": "b"}]}, "ab", [[2, 0]])
        self.assertEqual([p.text for p in decode(cost, tokens, scores, weight=0)], ["b"])

    def test_unreachable_gaps_never_call_model_without_legal_tokens(self):
        tokens = AlphabetTokens("ab", ["a", "bb"])
        model = Mock(return_value=[[-0.1]])
        # Each position has an allowed character, but the second cannot start a token.
        self.assertEqual(decode([[0, np.inf], [np.inf, 0]], tokens, model), [])
        model.assert_called_once()
        empty_model = Mock()
        self.assertEqual(decode([[np.inf, np.inf]], tokens, empty_model), [])
        self.assertEqual(decode(np.empty((0, 2)), tokens, empty_model), [])
        empty_model.assert_not_called()

    def test_invalid_inputs(self):
        for chars, decoded, max_chars in [
            ("", ["a"], 1),
            ("aa", ["a"], 1),
            ("a", ["a"], 0),
            ("a", ["a"], True),
            ("a", [None], 1),
        ]:
            with self.subTest(chars=chars, decoded=decoded, max_chars=max_chars):
                with self.assertRaises(ValueError):
                    AlphabetTokens(chars, decoded, max_chars)
        tokens = AlphabetTokens("ab", ["a", "b"])

        def model(prefixes, ids):
            return np.zeros((len(prefixes), len(ids)))

        for cost in ([[0]], [[-1, 0]], [[np.nan, 0]], [0, 0]):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                decode(cost, tokens, model)
        for kwargs in (
            {"beam": 0},
            {"beam": True},
            {"weight": -1},
            {"weight": np.inf},
            {"weight": np.nan},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                decode([[0, 0]], tokens, model, **kwargs)
        for invalid in ([[0]], [[np.nan, 0]], [[0.1, 0]]):
            with self.subTest(scores=invalid), self.assertRaises(ValueError):
                decode([[0, 0]], tokens, lambda prefixes, ids: invalid)
        for scores in ([[0]], [[np.nan, 0]], [[-1, 0]]):
            with self.subTest(visual=scores), self.assertRaises(ValueError):
                restricted_cost({"slots": [{"chars": "a"}]}, "ab", scores)

    def test_matches_exhaustive_search_on_small_example(self):
        words = ["a", "b", "ab"]
        tokens = AlphabetTokens("ab", words)
        cost = np.array([[0.2, 0.7], [0.5, 0.1], [0.3, 0.4]])
        logp = [-0.7, -0.9, -1.1]
        weight = 0.6

        def model(prefixes, ids):
            return [[logp[i] for i in ids] for _ in prefixes]

        # Enumerate all token sequences that fill exactly three character positions.
        candidates = []
        for n in range(1, 4):
            for ids in itertools.product(range(len(words)), repeat=n):
                text = "".join(words[i] for i in ids)
                if len(text) != len(cost):
                    continue
                visual = sum(cost[pos, "ab".index(char)] for pos, char in enumerate(text))
                language = sum(logp[i] for i in ids)
                candidates.append((language - weight * visual, ids, text, language, visual))
        candidates.sort(key=lambda x: (-x[0], x[1]))
        expected = {}
        for item in candidates:
            expected.setdefault(item[2], item)
        actual = decode(cost, tokens, model, beam=32, weight=weight)
        self.assertEqual([p.text for p in actual], list(expected))
        for path in actual:
            _, ids, _, language, visual = expected[path.text]
            self.assertEqual(path.tokens, ids)
            self.assertAlmostEqual(path.language, language)
            self.assertAlmostEqual(path.visual, visual)


if __name__ == "__main__":
    unittest.main()
