import tempfile
import unittest
from pathlib import Path

from mosaiclab.initials import propose_initials, read_initials


class InitialVotesTests(unittest.TestCase):
    def test_votes_ignore_frequency_and_ties_use_first_occurrence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "words.dict.yaml"
            path.write_text(
                "\ufeff---\nname: mock\n...\n  # comment\n"
                "甲乙\tJia3   yi3\t900000\n"
                "甲丙\tga4 bing3\t0\n"
                "甲丙\tga bing\t1\n"
                "丙丁\tpa1 ding1\t9999999\n"
                "乙\tYI1\t100\n",
                encoding="utf-8",
            )
            self.assertEqual(read_initials(path), {"甲": "g", "乙": "y", "丙": "b", "丁": "d"})

    def test_malformed_unaligned_non_han_and_comments_are_ignored(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "words"
            path.write_text(
                "# note\n---\n...\n甲乙\tjia1\n甲乙\tjia1 yi3 extra\n"
                "甲乙\t123 yi\n甲乙\tjia!! yi\n甲A\tjia a\n"
                "  # 甲乙\tjia yi\n甲乙\tjia yi\n",
                encoding="utf-8",
            )
            self.assertEqual(read_initials(path), {"甲": "j", "乙": "y"})

    def test_each_occurrence_votes_and_umlaut_tone_marks(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "words"
            path.write_text("甲甲乙\tjia4 ga1 lǜ\n甲丙\tga3 nǚ\n", encoding="utf-8")
            self.assertEqual(read_initials(path), {"甲": "g", "乙": "l", "丙": "n"})

    def test_empty_and_unicode_han(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "words"
            path.write_text("---\n# comment\n", encoding="utf-8")
            self.assertEqual(read_initials(path), {})
            path.write_text("𠀀甲\the1 jia3\n", encoding="utf-8")
            self.assertEqual(read_initials(path), {"𠀀": "h", "甲": "j"})

    def test_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                read_initials(Path(temp) / "absent")


class InitialProposalTests(unittest.TestCase):
    def setUp(self):
        self.initials = {"甲": "a", "乙": "b", "丙": "c", "丁": "d"}

    def test_one_mismatch_preserves_case_and_one_based_position(self):
        self.assertEqual(
            propose_initials("前AbX后", ["甲乙丙"], self.initials),
            [{"text": "前AbC后", "position": 2, "phrase": "甲乙丙"}],
        )

    def test_hamming_distance_must_be_exactly_one(self):
        self.assertEqual(propose_initials("abc", ["甲乙丙"], self.initials), [])
        self.assertEqual(propose_initials("axx", ["甲乙丙"], self.initials), [])
        self.assertEqual(propose_initials("x", ["甲乙丙"], self.initials), [])
        self.assertEqual(propose_initials("ax", ["甲乙丙"], self.initials), [])
        self.assertEqual(propose_initials("aXc", [], self.initials), [])
        self.assertEqual(propose_initials("aXc", ["甲乙丙"], {}), [])

    def test_sliding_windows_and_multiple_segments_change_one_at_a_time(self):
        self.assertEqual(
            propose_initials("aXc bXd", ["甲乙丙丁"], self.initials),
            [
                {"text": "aBc bXd", "position": 1, "phrase": "甲乙丙"},
                {"text": "aXc bCd", "position": 5, "phrase": "乙丙丁"},
            ],
        )

    def test_distinct_proposals_follow_source_order(self):
        self.assertEqual(
            propose_initials("aXc", ["甲丁丙；甲乙丙"], self.initials),
            [
                {"text": "aDc", "position": 1, "phrase": "甲丁丙"},
                {"text": "aBc", "position": 1, "phrase": "甲乙丙"},
            ],
        )

    def test_duplicate_proposal_keeps_earliest_source(self):
        mapping = self.initials | {"戊": "a", "己": "b", "庚": "c"}
        result = propose_initials("aXc", ["甲乙丙", "戊己庚", "甲乙丙"], mapping)
        self.assertEqual(result, [{"text": "aBc", "position": 1, "phrase": "甲乙丙"}])

    def test_other_lines_only_contiguous_han_and_full_run_length(self):
        self.assertEqual(propose_initials("aXc", ["甲乙，丙", "甲A乙丙"], self.initials), [])
        result = propose_initials("aXcd", ["前甲乙丙丁后"], self.initials)
        self.assertEqual(result, [{"text": "aBcd", "position": 1, "phrase": "甲乙丙丁"}])

    def test_invalid_or_missing_initials_do_not_form_candidates(self):
        for value in (None, "ab", "3", "é", 1, ""):
            with self.subTest(value=value):
                self.assertEqual(
                    propose_initials("aXc", ["甲乙丙"], self.initials | {"乙": value}), []
                )
        self.assertEqual(propose_initials("aXc", ["甲乙丙"], {"甲": "a", "丙": "c"}), [])
        self.assertEqual(
            propose_initials("aXc", ["甲乙丙"], self.initials | {"乙": "B"})[0]["text"], "aBc"
        )

    def test_numeric_delimiters_and_no_mutation(self):
        others = ["甲乙丙"]
        initials = dict(self.initials)
        result = propose_initials("2aXc9", others, initials)
        self.assertEqual(result, [{"text": "2aBc9", "position": 2, "phrase": "甲乙丙"}])
        self.assertEqual(others, ["甲乙丙"])
        self.assertEqual(initials, self.initials)


if __name__ == "__main__":
    unittest.main()
