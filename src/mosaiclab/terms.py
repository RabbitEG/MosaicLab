"""Look up user-provided domain terms in precomputed per-character costs.

A match receives the sum of its relative visual log scores. The null model
uses a uniformly drawn supported glyph for each position. This is a heuristic
ranking and does not turn rendering errors into calibrated probabilities.
"""

import math
from pathlib import Path

import numpy as np

from .workflow import digest, fresh, load_evidence, read_json, write_json


def compile_terms(words, chars):
    index = {c: i for i, c in enumerate(chars)}
    return {
        s: tuple(index[c] for c in s)
        for s in sorted(set(words))
        if len(s) >= 2 and all(c in index for c in s)
    }


def locate(matrix, lexicon, *, limit, scale):
    """Compare every encodable term at every location that fits the line."""
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(limit) and limit >= 0):
        raise ValueError("invalid threshold or scale")
    count = len(matrix)
    finite = np.isfinite(matrix)
    if np.isnan(matrix).any() or (matrix < 0).any():
        raise ValueError("expected nonnegative errors or infinity")
    best = matrix.min(axis=1, keepdims=True)
    # Recenter before exponentiating. Ignore completely unsupported positions
    # but keep them in the multiple-comparison count.
    energy = -0.5 * (matrix / scale) ** 2
    relative = energy + 0.5 * (np.where(np.isfinite(best), best, 0) / scale) ** 2
    total = np.exp(relative).sum(1)
    norm = np.log(np.where(total > 0, total, 1) / finite.sum(1).clip(min=1))
    trials = 0
    matches = []
    for term, indices in lexicon.items():
        for start in range(count - len(term) + 1):
            trials += 1
            rows = np.arange(start, start + len(term))
            errors = matrix[rows, indices]
            if np.max(errors) <= limit:
                score = float((relative[rows, indices] - norm[rows]).sum())
                matches.append(
                    dict(term=term, position=start + 1, errors=errors.tolist(), score=score)
                )
    matches.sort(key=lambda r: -r["score"])
    return matches, trials


def propose(text, matches, trials):
    """Substitute at most one strong term. Leave unmatched lines as they are."""
    if not text or not matches or matches[0]["score"] <= math.log(max(trials, 1)):
        return text
    word = matches[0]["term"]
    start = matches[0]["position"] - 1
    return text[:start] + word + text[start + len(word) :]


def run_terms(folder: Path, wordlist: Path, out: Path):
    meta, matrices = load_evidence(folder)
    results = read_json(folder / "results.json")
    words = [s.strip() for s in wordlist.read_text(encoding="utf-8-sig").splitlines()]
    lexicon = compile_terms(words, meta["charset"])
    if not lexicon:
        raise ValueError("词表没有可编码的多字词")
    choices = {}
    rows = []
    for info, row, matrix in zip(meta["lines"], results["lines"], matrices, strict=True):
        if row["id"] != info["id"]:
            raise ValueError("字位矩阵和首选结果的行号不一致")
        matches, trials = locate(matrix, lexicon, limit=row["limit"], scale=row["scale"])
        original = row["top"][0]["text"] if row["top"] else ""
        guess = propose(original, matches, trials)
        choices[row["id"]] = guess
        rows.append(
            dict(
                id=row["id"],
                original=original,
                proposal=guess,
                trials=trials,
                threshold=math.log(max(1, trials)),
                matches=matches,
            )
        )
    fresh(out)
    write_json(
        out / "terms.json",
        dict(
            words_sha256=digest(wordlist),
            evidence_sha256=digest(folder / "errors.npz"),
            results_sha256=digest(folder / "results.json"),
            terms=len(lexicon),
            lines=rows,
        ),
    )
    write_json(out / "prediction.json", choices)
    return choices
