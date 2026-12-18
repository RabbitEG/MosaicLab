"""Evaluate layout candidate coverage after inference, using a separate reference file."""

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from .evaluate import references
from .layouts import load
from .workflow import digest


def measure(lines, chars, matrices, truth, limit=21.0):
    """Measure the first path, per-slot union and whole-row common-path coverage.

    Path indices and position numbers in the report are one-based. A pathless row
    contributes zero eligible choices at each position to both size summaries.
    """
    if (
        isinstance(limit, bool)
        or not isinstance(limit, (int, float))
        or not math.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("limit must be finite and nonnegative")
    if not isinstance(chars, str) or not chars or len(chars) != len(set(chars)):
        raise ValueError("invalid charset")
    ids = [row["id"] for row in lines]
    if (
        not lines
        or len(ids) != len(set(ids))
        or not isinstance(truth, dict)
        or set(truth) != set(ids)
    ):
        raise ValueError("line IDs must match uniquely")
    index = {c: i for i, c in enumerate(chars)}
    details = {}
    first_counts, union_counts = [], []
    first_hits = union_hits = first_rows = union_rows = common_rows = 0
    for row, matrix in zip(lines, matrices, strict=True):
        ident = row["id"]
        answer = truth[ident]
        if type(row["count"]) is not int or row["count"] < 1:
            raise ValueError("line count must be a positive integer")
        if not isinstance(answer, str) or not answer or len(answer) != row["count"]:
            raise ValueError(f"reference length differs from measured slots for {ident}")
        matrix = np.asarray(matrix)
        if (
            matrix.shape != (len(row["candidates"]), row["count"], len(chars))
            or matrix.dtype.kind != "f"
            or np.isnan(matrix).any()
            or np.isneginf(matrix).any()
        ):
            raise ValueError("invalid score matrix")
        eligible = matrix <= limit
        union = eligible.any(axis=0)
        first = eligible[0] if len(eligible) else np.zeros_like(union)
        matches = np.zeros((len(matrix), row["count"]), dtype=bool)
        for pos, char in enumerate(answer):
            if char in index:
                matches[:, pos] = eligible[:, pos, index[char]]
        covered = matches.any(axis=0)
        first_match = matches[0] if len(matches) else np.zeros(row["count"], dtype=bool)
        common = (np.flatnonzero(matches.all(axis=1)) + 1).tolist()
        positions = []
        for pos in range(row["count"]):
            nfirst, nunion = int(first[pos].sum()), int(union[pos].sum())
            first_counts.append(nfirst)
            union_counts.append(nunion)
            positions.append(
                dict(
                    position=pos + 1,
                    first_count=nfirst,
                    union_count=nunion,
                    first_covered=bool(first_match[pos]),
                    union_covered=bool(covered[pos]),
                    paths=(np.flatnonzero(matches[:, pos]) + 1).tolist(),
                )
            )
        first_hits += int(first_match.sum())
        union_hits += int(covered.sum())
        first_rows += bool(first_match.all())
        union_rows += bool(covered.all())
        common_rows += bool(common)
        details[ident] = dict(positions=positions, common_paths=common)
    summary = dict(
        lines=len(lines),
        characters=len(first_counts),
        first=dict(
            covered=first_hits,
            complete=first_rows,
            mean_candidates=statistics.mean(first_counts),
            median_candidates=statistics.median(first_counts),
        ),
        union=dict(
            covered=union_hits,
            complete=union_rows,
            mean_candidates=statistics.mean(union_counts),
            median_candidates=statistics.median(union_counts),
        ),
        common_path=dict(complete=common_rows),
    )
    return dict(limit=limit, summary=summary, lines=details)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=float, default=21.0)
    args = parser.parse_args(argv)
    meta, matrices = load(args.folder)
    truth = references(args.reference, meta["lines"])
    result = measure(meta["lines"], meta["charset"], matrices, truth, args.limit)
    result["inputs"] = dict(
        layouts=digest(args.folder / "layouts.json"),
        scores=digest(args.folder / "scores.npz"),
        reference=digest(args.reference),
    )
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
