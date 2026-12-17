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


def point_terms(table: Path, prediction: Path, wordlist: Path, out: Path):
    """Check conservative domain replacements against a measured point layout.

    Convert visual cost increments into the equivalent error with scale 1.
    Keep all encodable trials in the search penalty, including two-letter
    distractions, but permit changes only for terms of at least three Hanzi.
    """
    meta = read_json(table / "substitutions.json")
    if "deltas_sha256" in meta and meta["deltas_sha256"] != digest(table / "deltas.npz"):
        raise ValueError("替换表与误差矩阵的哈希不一致")
    texts = read_json(prediction)
    chars = meta["charset"]
    words = [s.strip() for s in wordlist.read_text(encoding="utf-8-sig").splitlines()]
    lexicon = compile_terms(words, chars)
    if not lexicon:
        raise ValueError("词表没有可编码的多字词")
    keys = [row["id"] for row in meta["lines"]]
    if not isinstance(texts, dict) or len(keys) != len(set(keys)) or set(keys) != set(texts):
        raise ValueError("替换表与预测行号不一致")
    records = []
    output = {}
    with np.load(table / "deltas.npz", allow_pickle=False) as arrays:
        for row in meta["lines"]:
            key = row["id"]
            text = texts[key]
            if not isinstance(text, str) or len(text) != len(row["text"]):
                raise ValueError("预测和替换表必须等长")
            matches, trials = [], 0
            if text:
                loss = np.asarray(arrays[row["array"]], dtype=float)
                if loss.shape != (len(text), len(chars)) or (loss < 0).any():
                    raise ValueError("替换代价矩阵不匹配")
                candidates, trials = locate(np.sqrt(2 * loss), lexicon, limit=4, scale=1)
                for candidate in candidates:
                    term = candidate["term"]
                    start = candidate["position"] - 1
                    current = text[start : start + len(term)]
                    if len(term) >= 3 and all("一" <= c <= "鿿" for c in term + current):
                        matches.append(candidate)
            guess = propose(text, matches, trials)
            output[key] = guess
            records.append(
                dict(
                    id=key,
                    original=text,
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
            prediction_sha256=digest(prediction),
            deltas_sha256=digest(table / "deltas.npz"),
            terms=len(lexicon),
            lines=records,
        ),
    )
    write_json(out / "prediction.json", output)
    return output
