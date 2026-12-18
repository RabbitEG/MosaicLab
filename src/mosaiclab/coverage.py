"""Measure candidate retention after inference. Never invoked by the recognition pipeline."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from .evaluate import references
from .links import load_clues
from .workflow import digest, fresh, read_json, write_json


def measure(lines, chars, matrices, truth, prediction=None, cutoffs=(1, 10, 30, 90, 100)):
    """Report literal display rank and tie-aware image-only rank separately."""
    if not cutoffs or any(type(k) is not int or k < 1 for k in cutoffs):
        raise ValueError("cutoffs must be positive integers")
    ids = {row["id"] for row in lines}
    if not lines or set(truth) != ids or (prediction is not None and set(prediction) != ids):
        raise ValueError("line IDs must match")
    counts = []
    details = {}
    reasons = Counter()
    summary = dict(lines=len(lines), reachable=0, covered=0)
    if prediction is not None:
        summary.update(correct=0, exact=0)
    by_k = {str(k): dict(listed=0, visual_best=0, visual_worst=0) for k in sorted(set(cutoffs))}
    index = {c: i for i, c in enumerate(chars)}
    for row, matrix in zip(lines, matrices, strict=True):
        key = row["id"]
        answer = truth[key]
        if not isinstance(answer, str) or not answer or len(answer) != len(row["slots"]):
            raise ValueError(f"reference length differs from measured slots for {key}")
        if prediction is not None:
            guess = prediction[key]
            if not isinstance(guess, str) or (guess and len(guess) != len(answer)):
                raise ValueError(f"unexpected prediction length for {key}")
            summary["exact"] += guess == answer
        positions = []
        for j, (slot, values, letter) in enumerate(zip(row["slots"], matrix, answer, strict=True)):
            letters = slot["chars"]
            counts.append(len(letters))
            rank = letters.find(letter) + 1
            entry = dict(position=j + 1, count=len(letters), rank=rank or None)
            if rank:
                summary["covered"] += 1
                scores = values[[index[c] for c in letters]]
                reference = values[index[letter]]
                best = 1 + int(np.count_nonzero(scores < reference))
                worst = int(np.count_nonzero(scores <= reference))
                entry.update(visual_best=best, visual_worst=worst)
                for k, scores_at_k in by_k.items():
                    scores_at_k["listed"] += rank <= int(k)
                    scores_at_k["visual_best"] += best <= int(k)
                    scores_at_k["visual_worst"] += worst <= int(k)
            if prediction is not None:
                hit = guess[j : j + 1] == letter
                entry["correct"] = hit
                summary["correct"] += hit
                if not hit:
                    reason = "ranking" if rank else "excluded" if letter in index else "alphabet"
                    reasons[reason] += 1
                    entry["miss"] = reason
            positions.append(entry)
        details[key] = positions
        summary["reachable"] += all(item["rank"] for item in positions)
    summary.update(characters=len(counts), median_candidates=statistics.median(counts), at=by_k)
    if prediction is not None:
        summary["misses"] = dict(reasons)
    return dict(summary=summary, lines=details)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clues", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--prediction", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--at", nargs="+", type=int, default=[1, 10, 30, 90, 100])
    args = p.parse_args(argv)
    lines, chars, matrices = load_clues(args.clues)
    truth = references(args.reference, lines)
    prediction = read_json(args.prediction) if args.prediction else None
    if args.prediction and not isinstance(prediction, dict):
        p.error("prediction must be a mapping")
    result = measure(lines, chars, matrices, truth, prediction, args.at)
    result["inputs"] = dict(
        clues=digest(args.clues / "clues.json"),
        scores=digest(args.clues / "scores.npz"),
        reference=digest(args.reference),
        prediction=digest(args.prediction) if args.prediction else None,
    )
    fresh(args.out)
    write_json(args.out / "coverage.json", result)
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
