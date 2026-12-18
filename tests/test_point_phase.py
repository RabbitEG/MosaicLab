import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import context_local
import point_phase as phase

from mosaiclab import cards, phase_map
from mosaiclab.links import load_clues
from mosaiclab.workflow import digest, read_json, write_json


class PhaseTests(unittest.TestCase):
    def test_blend_and_no_disabled_infinity_contamination(self):
        old, new = [np.array([8.0, 4.0, np.inf])], [np.array([0.0, 2.0, 5.0])]
        for bad in (float("nan"), True, -1, 1.1):
            with self.assertRaises(ValueError):
                context_local.blend_phase(old, new, bad)
        self.assertIs(context_local.blend_phase(old, new, 1), new)
        self.assertIs(context_local.blend_phase(old, new, 0), old)
        np.testing.assert_array_equal(
            context_local.blend_phase(old, new, 0.25)[0], [6.0, 3.5, np.inf]
        )

    def test_pen_prior_normalized_and_coherent(self):
        offsets, log_p = phase.shifts(10.5, 20.5, 6)
        self.assertEqual(len(set(map(tuple, offsets))), len(offsets))
        self.assertTrue(((0 <= offsets) & (offsets <= 10)).all())
        self.assertIn((5,) * 6, set(map(tuple, offsets)))
        self.assertIn((7, 5, 7, 5, 7, 5), set(map(tuple, offsets)))
        self.assertAlmostEqual(np.exp(log_p).sum(), 1)

    def test_hold_out_one_line_and_no_peeking(self):
        q = np.log([0.25, 0.75])
        a = np.array([[5.0, 2.0, 3.0], [1.0, 7.0, 1.0]])
        w = phase.held_out(a, q)
        np.testing.assert_allclose(w.sum(0), 1)
        np.testing.assert_allclose(phase.held_out(a[:, :1], q)[:, 0], np.exp(q))
        a[:, 1] = [1e9, -1e9]
        changed = phase.held_out(a, q)
        np.testing.assert_array_equal(w[:, 1], changed[:, 1])
        self.assertNotEqual(w[0, 0], changed[0, 0])

    @staticmethod
    def line():
        return dict(
            count=1,
            size=12,
            sampling=dict(left=5, baseline=12, advance=12, points=[[6, 8, 1, 1]], sample_radius=1),
        )

    def test_geometry(self):
        source = np.full((4, 4), 100, dtype=np.uint8)
        first, other = self.line(), self.line()
        meta = dict(lines=[first, other])
        groups, left, advance, size = phase.observations(meta, source)
        np.testing.assert_equal(groups[0][0][2], [155])
        self.assertEqual((left, advance, size), (5, 12, 12))
        other["sampling"]["advance"] += 1
        with self.assertRaisesRegex(ValueError, "share"):
            phase.observations(meta, source)
        first["sampling"]["points"].append([7, 9, 1, 1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            phase.observations(meta, source)

    def test_reject_unmeasured_and_extreme_inputs(self):
        for n in (0, 65):
            with self.assertRaisesRegex(ValueError, "1..64 observed"):
                phase.config([[([0] * n, [0] * n, [0] * n)]], 20, 20, 20, [0])
        for left, advance, size in [(-1, 1, 20), (2, 0, 15), (1, 1, float("nan"))]:
            with self.assertRaises(ValueError):
                phase.config([[([1], [1], [128])]], left, advance, size, [0])
        with self.assertRaises(ValueError):
            phase.config([[([1], [1], [128])]], 1, 10, 10, [np.nan])

    def test_end_to_end_against_exact_glyphs(self):
        def fake(face, chars, size, u, v):
            return np.broadcast_to(np.array([0, 255], np.uint8), (7, 11, len(u), 2))

        groups = [[([0], [1], [0]), ([3, 4], [0, 1], [255, 255])], [([1], [1], [255])]]
        with mock.patch.object(phase, "render", fake):
            arrays, n = phase.scores(None, "AB", groups, 10.5, 12, 12, np.zeros(2))
        self.assertGreater(n, 1)
        self.assertEqual([m.shape for m in arrays], [(2, 2), (1, 2)])
        y = -np.log(0.004 + 0.996 / (1 + 17**2))
        np.testing.assert_allclose(arrays[0], [[0, y], [2 * y, 0]], atol=1e-10)
        np.testing.assert_allclose(arrays[1], [[y, 0]], atol=1e-10)

    def test_reader_sheet_follows_frequency_source_and_line_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text("AB\nAB\nAC\n", encoding="utf-8")
            matrix = np.array([[0.0, 8.0, 9.0], [7.0, 0.0, 0.0]])
            phase.export(
                [{"id": "one"}, {"id": "two"}],
                "ABC",
                [matrix, matrix[:1]],
                np.zeros(3),
                2,
                root / "phase",
                {"corpus": digest(corpus)},
            )
            phase_map.export(root / "phase", root / "no-pairs")
            text = (root / "no-pairs/map.txt").read_text(encoding="utf-8")
            self.assertNotIn("/", text)
            phase_map.export(root / "phase", root / "pairs", corpus=corpus)
            lines = (root / "pairs/map.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "#one AB BC  /  AB")
            self.assertEqual(lines[1].strip(), "#two AB  /")
            self.assertEqual(lines[4], "2 B0 C0")
            self.assertEqual(lines[6], "1 A0 B8")
            corpus.write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same corpus"):
                phase_map.export(root / "phase", root / "bad", corpus=corpus)

    def test_export_shortlist_does_not_truncate_costs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "phase"
            matrix = np.array([[0.0, 0.5, 0.75], [2.0, 0.0, 3.0]])
            hashes = {"job.json": "x"}
            phase.export(
                [{"id": "x"}],
                "ABC",
                [matrix],
                np.array([-5.0, -1.0, -1.0]),
                1,
                dest,
                {"source": hashes},
            )
            rows, chars, arrays = load_clues(dest)
            self.assertEqual([s["chars"] for s in rows[0]["slots"]], ["B", "B"])
            np.testing.assert_array_equal(arrays[0], matrix)
            np.testing.assert_array_equal(
                context_local.phase_inputs(dest, hashes, rows, chars)[0], matrix
            )
            write_json(root / "prediction.json", {"x": "AB"})
            packet = cards.export(dest, root / "prediction.json", root / "packet", hide_text=True)
            self.assertEqual(packet["x"]["paths"][0]["slots"][0], ["B", [0.5]])
            self.assertEqual(packet["x"]["base"], "□□")
            for wrong in [{}, {"job.json": "y"}]:
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    context_local.phase_inputs(dest, wrong, rows, chars)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                context_local.phase_inputs(dest, hashes, rows, "BAC")
            info = read_json(dest / "clues.json")
            info["scores_sha256"] = "broken"
            write_json(dest / "clues.json", info)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                context_local.phase_inputs(dest, hashes, rows, chars)


if __name__ == "__main__":
    unittest.main()
