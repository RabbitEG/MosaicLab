import unittest
from unittest.mock import Mock

from mosaiclab.date_consistency import temporal_fields
from mosaiclab.joint import _schedule_probe


class ScheduleProbe(unittest.TestCase):
    def test_fields_need_valid_complete_distinct_dates_or_times(self):
        self.assertEqual(temporal_fields("2025年2月29日 13月5日 999月7日 32:00 24:60"), 0)
        self.assertEqual(temporal_fields("明年05月2日、5月02日再见"), 1)
        self.assertEqual(temporal_fields("9:05和09:05，09:05"), 1)
        self.assertEqual(temporal_fields("10:50到12:20"), 2)
        self.assertEqual(temporal_fields("2024年2月29日10:05"), 2)
        self.assertEqual(temporal_fields("1、2、3、星期四或6月2"), 0)

    def test_single_hint_on_different_lines_is_insufficient(self):
        options = {"schedule": "auto", "latin": True}
        decode = Mock(
            side_effect=[[dict(text="见面安排在9:30")], [dict(text="下个月是1月2日")], []]
        )
        rows = [dict(id=str(i), count=c) for i, c in enumerate([7, 8, 8, 10])]
        chosen, trials, cache = _schedule_probe(rows, options, decode)
        self.assertFalse(chosen["schedule"])
        self.assertTrue(chosen["latin"])
        self.assertEqual(options["schedule"], "auto")
        self.assertEqual([t["fields"] for t in trials], [1, 1, 0])
        self.assertEqual(cache, {})

    def test_keep_decoded_candidates_only_if_branch_matches(self):
        c = [dict(text="8:30到12:50")]
        decode = Mock(return_value=c)
        options = {"schedule": "auto", "latin": True, "latin_tail": 2}
        rows = [dict(id="one", count=10), dict(id="two", count=11)]
        chosen, trials, cache = _schedule_probe(rows, options, decode)
        self.assertEqual(
            chosen, dict(schedule=True, latin=False, latin_tail=2, fallback_latin=True)
        )
        self.assertEqual(trials, [dict(id="one", fields=2)])
        self.assertIs(cache["one"], c)
        decode.assert_called_once_with(rows[0], chosen)
