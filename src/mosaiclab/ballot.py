"""Conservative multi-model review against full fixed-position visual errors."""

import argparse
import math
import random
from pathlib import Path

import numpy as np

from .workflow import digest, fresh, read_json, write_json


def _measure(text, matrix, index, limit):
    """Describe all unsupported, absent, extra, or above-threshold characters."""
    misses = []
    for pos in range(max(len(text), len(matrix))):
        char = text[pos] if pos < len(text) else None
        if pos >= len(matrix):
            reason, cost = "outside_measurement", None
        elif char is None:
            reason, cost = "missing_character", None
        elif char not in index:
            reason, cost = "outside_charset", None
        else:
            value = float(matrix[pos, index[char]])
            if not math.isfinite(value):
                reason, cost = "unsupported_or_unsampled", None
            elif value > limit:
                reason, cost = "above_limit", value
            else:
                continue
        misses.append(dict(position=pos + 1, char=char, reason=reason, cost=cost))
    return misses


def run_ballot(folder, prediction, proposals, out, *, judges=()):
    """Select a unique eligible first choice, optionally resolving ties via external votes."""
    folder, prediction, out = Path(folder), Path(prediction), Path(out)
    if not isinstance(proposals, (list, tuple)) or not proposals:
        raise ValueError("at least one proposal file is required")
    files = [Path(p) for p in proposals]
    reviewers = [Path(p) for p in judges]
    if len(reviewers) == 1:
        raise ValueError("multiple independent judges are required")
    resolved = [p.resolve(strict=True) for p in files + reviewers]
    for i, path in enumerate(resolved):
        if any(path.samefile(other) for other in resolved[:i]):
            raise ValueError("duplicate proposal file")

    results_path, evidence_path, matrix_path = (
        folder / "results.json",
        folder / "evidence.json",
        folder / "errors.npz",
    )
    results, evidence, base = (read_json(p) for p in (results_path, evidence_path, prediction))
    if not isinstance(results, dict) or not isinstance(evidence, dict):
        raise ValueError("invalid measurement metadata")
    if "errors_sha256" in evidence and evidence["errors_sha256"] != digest(matrix_path):
        raise ValueError("evidence and error matrix hashes differ")
    job = results.get("job_sha256")
    if not isinstance(job, str) or not job or job != evidence.get("job_sha256"):
        raise ValueError("results and evidence job hashes differ")
    chars, rows, measured = evidence.get("charset"), evidence.get("lines"), results.get("lines")
    if not isinstance(chars, str) or len(chars) != len(set(chars)):
        raise ValueError("invalid evidence character set")
    if not isinstance(rows, list) or not isinstance(measured, list) or len(rows) != len(measured):
        raise ValueError("result and evidence lines differ")
    ids = []
    for row, line in zip(rows, measured, strict=True):
        if not isinstance(row, dict) or not isinstance(line, dict):
            raise ValueError("invalid measurement line")
        ident, count, limit = row.get("id"), row.get("count"), line.get("limit")
        if not isinstance(ident, str) or ident != line.get("id") or ident in ids:
            raise ValueError("result and evidence line ids differ or repeat")
        if type(count) is not int or count < 0:
            raise ValueError("invalid character count")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not math.isfinite(limit)
            or limit < 0
        ):
            raise ValueError("invalid per-line limit")
        slots = line.get("slots")
        if not isinstance(slots, list) or len(slots) != count:
            raise ValueError("result slots do not match evidence count")
        ids.append(ident)
    if (
        not isinstance(base, dict)
        or set(base) != set(ids)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in base.items())
    ):
        raise ValueError("base prediction line ids or values are invalid")
    if any(len(base[row["id"]]) not in (0, row["count"]) for row in rows):
        raise ValueError("base prediction length does not match measurement")

    model_data = []
    for path in files:
        model = read_json(path)
        if not isinstance(model, dict) or not set(model) <= set(ids):
            raise ValueError("proposal has unknown line ids or is not an object")
        if any(
            not isinstance(k, str)
            or not isinstance(v, list)
            or not all(isinstance(text, str) for text in v)
            for k, v in model.items()
        ):
            raise ValueError("each proposal must be a list of strings")
        model_data.append(model)
    opinions = [read_json(p) for p in reviewers]
    if any(
        not isinstance(o, dict)
        or not all(isinstance(v, str) for v in o.values())
        or (o and not set(ids).intersection(o))
        for o in opinions
    ):
        raise ValueError("judge must return a matching line-to-string mapping or abstain")
    index = {c: i for i, c in enumerate(chars)}
    choices, audit_lines = {}, []
    with np.load(matrix_path, allow_pickle=False) as arrays:
        for n, (row, line) in enumerate(zip(rows, measured, strict=True)):
            ident = row["id"]
            if str(n) not in arrays:
                raise ValueError("missing line error matrix")
            matrix = np.asarray(arrays[str(n)], dtype=float)
            if (
                matrix.shape != (row["count"], len(chars))
                or np.isnan(matrix).any()
                or (matrix < 0).any()
            ):
                raise ValueError("invalid error matrix")
            candidates = {}
            for model_number, model in enumerate(model_data, 1):
                for rank, text in enumerate(model.get(ident, []), 1):
                    sources = candidates.setdefault(text, [])
                    sources.append(dict(model=model_number, rank=rank))
            records = []
            for text, sources in candidates.items():
                misses = _measure(text, matrix, index, line["limit"])
                records.append(dict(text=text, sources=sources, eligible=not misses, misses=misses))
            eligible = [candidate for candidate in records if candidate["eligible"]]
            if not eligible:
                choice, reason = base[ident], "no_eligible_candidate"
            elif len(eligible) > 1:
                choice, reason = base[ident], "multiple_eligible_candidates"
                if opinions:
                    reason = "no_endorsed_first_choice"
                    for item in eligible:
                        voters = [
                            i for i, o in enumerate(opinions, 1) if o.get(ident) == item["text"]
                        ]
                        item["judges"] = voters
                        if len(voters) > len(opinions) / 2 and any(
                            source["rank"] == 1 for source in item["sources"]
                        ):
                            choice = item["text"]
                            reason = "unchanged" if choice == base[ident] else "endorsed"
            elif not any(source["rank"] == 1 for source in eligible[0]["sources"]):
                choice, reason = base[ident], "eligible_not_ranked_first"
            else:
                choice = eligible[0]["text"]
                reason = "unchanged" if choice == base[ident] else "selected"
            choices[ident] = choice
            audit_lines.append(
                dict(
                    id=ident,
                    original=base[ident],
                    selected=choice,
                    reason=reason,
                    eligible_count=len(eligible),
                    candidates=records,
                )
            )
    manifest = dict(
        job_sha256=job,
        prediction_sha256=digest(prediction),
        results_sha256=digest(results_path),
        evidence_sha256=digest(evidence_path),
        errors_sha256=digest(matrix_path),
        proposals=[dict(model=i, sha256=digest(path)) for i, path in enumerate(files, 1)],
        lines=audit_lines,
    )
    if opinions:
        manifest["judges"] = [
            dict(judge=i, sha256=digest(path), votes={k: o[k] for k in ids if k in o})
            for i, (path, o) in enumerate(zip(reviewers, opinions, strict=True), 1)
        ]
    fresh(out)
    write_json(out / "prediction.json", choices)
    write_json(out / "audit.json", manifest)
    # Keep the same randomization on replay, without exposing the origin or rank.
    rng = random.Random(901)
    sheet = {}
    for row in audit_lines:
        options = list(
            dict.fromkeys(
                [row["original"]] + [item["text"] for item in row["candidates"] if item["eligible"]]
            )
        )
        rng.shuffle(options)
        sheet[row["id"]] = options
    write_json(out / "review.json", sheet)
    return choices


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("proposals", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--judge", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    run_ballot(args.run, args.base, args.proposals, args.out, judges=args.judge)


if __name__ == "__main__":
    main()
