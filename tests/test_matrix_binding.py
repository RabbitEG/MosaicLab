import base64
import importlib.util
import io
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaiclab.ballot import run_ballot
from mosaiclab.clues import load_substitutions
from mosaiclab.consensus import run_consensus
from mosaiclab.date_consistency import check_dates
from mosaiclab.joint import Layout
from mosaiclab.review import run_review
from mosaiclab.substitute import run_substitute
from mosaiclab.terms import point_terms
from mosaiclab.workflow import digest, export, load_evidence, rank, read_json, write_json


class MatrixBindingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_fixed_export_binding_and_legacy(self):
        img = io.BytesIO()
        Image.new("RGB", (1, 1), "white").save(img, format="PNG")
        preview = "data:image/png;base64," + base64.b64encode(img.getvalue()).decode()
        meta = dict(
            name="synthetic",
            mode="samples",
            grid=dict(step=1, origin=[0, 0]),
            charset="AB",
            charset_size=2,
            job_sha256="job",
            lines=[dict(id="x", count=1, box=[0, 0, 1, 1], preview=preview, limit=1, scale=1)],
        )
        arrays = [np.array([[0.0, 0.5]])]
        results = rank(meta, arrays)
        folder = self.root / "fixed"
        export(folder, meta, arrays, results)
        saved = read_json(folder / "evidence.json")
        self.assertEqual(saved["errors_sha256"], digest(folder / "errors.npz"))
        self.assertNotIn("errors_sha256", meta)
        load_evidence(folder)
        base, proposal = self.root / "base.json", self.root / "model.json"
        write_json(base, {"x": "A"})
        write_json(proposal, {"x": ["B"]})
        self.assertEqual(run_ballot(folder, base, [proposal], self.root / "first"), {"x": "B"})
        # Equal-shaped but unrelated replacement data must not be silently accepted.
        np.savez_compressed(folder / "errors.npz", **{"0": np.array([[0.0, 0.2]])})
        with self.assertRaisesRegex(ValueError, "哈希"):
            load_evidence(folder)
        with self.assertRaisesRegex(ValueError, "hash"):
            run_ballot(folder, base, [proposal], self.root / "bad")
        self.assertFalse((self.root / "bad").exists())
        # Legacy metadata without the new field remains readable.
        del saved["errors_sha256"]
        write_json(folder / "evidence.json", saved)
        load_evidence(folder)
        self.assertEqual(run_ballot(folder, base, [proposal], self.root / "old"), {"x": "B"})

    def _make_substitution(self):
        image, font, job, joint = (
            self.root / name for name in ("image.png", "font", "job.json", "joint.json")
        )
        Image.new("L", (2, 2), 0).save(image)
        font.write_bytes(b"font fixture")
        write_json(job, {"image": "image.png", "font": "font"})
        write_json(
            joint,
            dict(
                input_sha256=digest(image),
                font_sha256=digest(font),
                job_sha256=digest(job),
                charset="AB",
                font_index=0,
                mode="point",
                grid=dict(step=1, origin=[0, 0]),
                lines=[
                    dict(
                        id="x",
                        box=[0, 0, 1, 1],
                        bg=0,
                        fg=255,
                        layout=asdict(Layout(size=2, advance=2, baseline=0)),
                        candidates=[dict(text="A", x=[0], spaced=[])],
                    )
                ],
            ),
        )
        folder = self.root / "sub"
        with (
            patch("mosaiclab.substitute.FontBank"),
            patch("mosaiclab.substitute.replacements", return_value=np.array([[0.0, 0.5]])),
        ):
            run_substitute(job, joint, folder)
        return folder

    def test_mixed_export_binding_and_legacy(self):
        folder = self._make_substitution()
        saved = read_json(folder / "substitutions.json")
        self.assertEqual(saved["deltas_sha256"], digest(folder / "deltas.npz"))
        load_substitutions(folder)
        base, p1, p2 = (self.root / name for name in ("base.json", "one.json", "two.json"))
        write_json(base, {"x": "A"})
        write_json(p1, {"x": "B"})
        write_json(p2, {"x": "B"})
        self.assertEqual(run_consensus(folder, base, [p1, p2], self.root / "first"), {"x": "B"})
        np.savez_compressed(folder / "deltas.npz", line_1=np.array([[0.0, 0.2]]))
        with self.assertRaisesRegex(ValueError, "哈希"):
            load_substitutions(folder)
        with self.assertRaisesRegex(ValueError, "hash"):
            run_consensus(folder, base, [p1, p2], self.root / "bad")
        self.assertFalse((self.root / "bad").exists())
        del saved["deltas_sha256"]
        write_json(folder / "substitutions.json", saved)
        load_substitutions(folder)
        self.assertEqual(run_consensus(folder, base, [p1, p2], self.root / "old"), {"x": "B"})

    def test_other_mixed_consumers_verify_new_hash_and_accept_legacy(self):
        folder = self._make_substitution()
        base = self.root / "base.json"
        write_json(base, {"x": "A"})
        proposal = self.root / "proposal.json"
        write_json(proposal, {"x": "B"})
        words = self.root / "words.txt"
        words.write_text("AB\n", encoding="utf-8")
        run = self.root / "review-run"
        run.mkdir()
        (run / "substitute").symlink_to(folder, target_is_directory=True)
        write_json(run / "prediction.json", {"x": "A"})
        script = Path(__file__).resolve().parents[1] / "scripts/masked_local.py"
        spec = importlib.util.spec_from_file_location("binding_masked_local", script)
        masked = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(masked)

        def consumers(tag):
            return [
                lambda: check_dates(folder, base, self.root / f"dates-{tag}"),
                lambda: point_terms(folder, base, words, self.root / f"terms-{tag}"),
                lambda: run_review(run, proposal, self.root / f"review-{tag}"),
                lambda: masked.load_inputs(folder, base),
            ]

        for call in consumers("valid"):
            call()
        np.savez_compressed(folder / "deltas.npz", line_1=np.array([[0.0, 0.25]]))
        for call in consumers("bad"):
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, "哈希|hash"):
                call()
        for name in ("dates-bad", "terms-bad", "review-bad"):
            self.assertFalse((self.root / name).exists())
        meta = read_json(folder / "substitutions.json")
        del meta["deltas_sha256"]
        write_json(folder / "substitutions.json", meta)
        for call in consumers("legacy"):
            call()

    def test_point_mixture_inherits_evidence_binding(self):
        script = Path(__file__).resolve().parents[1] / "scripts/point_mixture.py"
        spec = importlib.util.spec_from_file_location("binding_point_mixture", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        image, font, job = (self.root / name for name in ("image.png", "font", "job.json"))
        Image.new("RGB", (2, 2), "white").save(image)
        font.write_bytes(b"font fixture")
        sampling = dict(left=0, baseline=1, advance=1, points=[])
        line = dict(id="x", box=[0, 0, 1, 1], count=1, sampling=sampling)
        write_json(
            job,
            dict(
                mode="samples", image="image.png", font="font", size=1, charset="AB", lines=[line]
            ),
        )
        folder = self.root / "fixed"
        folder.mkdir()
        np.savez_compressed(folder / "errors.npz", **{"0": np.array([[0.0, 0.5]])})
        meta = dict(
            mode="samples",
            job_sha256=digest(job),
            input_sha256=digest(image),
            font_sha256=digest(font),
            charset="AB",
            charset_size=2,
            image_size=[2, 2],
            lines=[{**line, "size": 1}],
            errors_sha256=digest(folder / "errors.npz"),
        )
        write_json(folder / "evidence.json", meta)
        module.validate(job, folder)
        np.savez_compressed(folder / "errors.npz", **{"0": np.array([[0.0, 0.25]])})
        with self.assertRaisesRegex(ValueError, "哈希"):
            module.validate(job, folder)
        del meta["errors_sha256"]
        write_json(folder / "evidence.json", meta)
        module.validate(job, folder)

    def test_consensus_rejects_shared_array_keys_even_if_shapes_match(self):
        folder = self._make_substitution()
        table = read_json(folder / "substitutions.json")
        table["lines"].append({**table["lines"][0], "id": "y"})
        write_json(folder / "substitutions.json", table)
        base, p1, p2 = (self.root / name for name in ("base.json", "one.json", "two.json"))
        for path, value in ((base, "A"), (p1, "B"), (p2, "B")):
            write_json(path, {"x": value, "y": value})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run_consensus(folder, base, [p1, p2], self.root / "bad")
        with self.assertRaises(ValueError):
            load_substitutions(folder)
        self.assertFalse((self.root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
