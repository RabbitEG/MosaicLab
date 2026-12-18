"""Make a compact, prediction-free reader sheet from a phase table."""

import argparse
from pathlib import Path

import numpy as np

from .links import load_clues
from .search import BigramLM
from .workflow import digest, fresh, read_json, write_json


def pairs(left, right, costs, freq, model):
    """Score pairs from at most the first 600 retained letters per position."""
    a, b = left[:600], right[:600]
    visual = costs[0, a, None] + costs[1, b][None, :]
    values = visual - 0.75 * model.transition(a, b) - 0.55 * freq[a, None] + 0.15 * freq[b]
    top = np.argsort(values.ravel(), kind="stable")[:3]
    return [
        model.chars[a[i]] + model.chars[b[j]] for i, j in zip(*np.unravel_index(top, values.shape))
    ]


def export(folder, out, *, corpus=None, legacy_lm=None):
    """Never read the baseline text. The only optional text is the original shared corpus."""
    folder, out = Path(folder), Path(out)
    info = read_json(folder / "clues.json")
    if info.get("mode") != "phase" or info.get("scores_sha256") != digest(folder / "scores.npz"):
        raise ValueError("a matching phase table is required")
    rows, chars, matrices = load_clues(folder)
    with np.load(folder / "scores.npz", allow_pickle=False) as archive:
        freq = archive["log_freq"].astype(float)
    if freq.shape != (len(chars),) or not np.isfinite(freq).all():
        raise ValueError("invalid frequency prior")
    if corpus and legacy_lm:
        raise ValueError("choose at most one frequency source")
    source = corpus or legacy_lm
    model = None
    if source:
        key = "legacy" if legacy_lm else "corpus"
        if digest(source) != info["inputs"].get(key):
            raise ValueError("use the same corpus as the single-image run")
        if legacy_lm:
            model = BigramLM.from_legacy(chars, legacy_lm)
        else:
            if len(chars) > 7000:
                raise ValueError("alphabet too large for a dense transition table")
            with Path(corpus).open(encoding="utf-8") as file:
                model = BigramLM(chars, (line.strip() for line in file))

    brief, details = [], []
    indices = {c: i for i, c in enumerate(chars)}
    for row, matrix in zip(rows, matrices, strict=True):
        row_id = row["id"]
        slots = [s["chars"] for s in row["slots"]]
        if not slots or not all(slots):
            raise ValueError("expected measured positions in every row")
        idx = [np.array([indices[c] for c in letters]) for letters in slots]
        links = [[] for _ in slots]
        if model is not None:
            for i in range(len(slots) - 1):
                links[i] = pairs(idx[i], idx[i + 1], matrix[i : i + 2], freq, model)
        summary = f"#{row_id} " + " ".join(s[:2] for s in slots)
        if model is not None:
            summary += "  /  " + " ".join(p[0] for p in links[:-1])
        brief.append(summary)
        details.append(f"#{row_id} {len(slots)} 字")
        for i, letters in enumerate(slots):
            d = matrix[i] - info["frequency_weight"] * freq
            joint = np.round(d[idx[i]] - d.min(), 3)
            top = " ".join(f"{c}{round(float(v), 1):g}" for c, v in zip(letters[:5], joint[:5]))
            details.append(
                " ".join(
                    [str(i + 1), top, letters[5:10], letters[10:25], letters[25:50], *links[i]]
                ).rstrip()
            )
    fresh(out)
    target = out / "map.txt"
    target.write_text("\n".join(brief + details) + "\n", encoding="utf-8")
    write_json(
        out / "audit.json",
        dict(
            clues=digest(folder / "clues.json"),
            scores=digest(folder / "scores.npz"),
            language_counts=digest(source) if source else None,
            output=digest(target),
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--corpus", type=Path)
    group.add_argument("--legacy-lm", type=Path)
    export(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
