"""Conservative fixed-position voting over independently supplied predictions."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .workflow import digest, fresh, read_json, write_json


def run_consensus(folder, prediction, proposals, out):
    """Apply strict-majority character votes only within measured visual limits."""
    folder, prediction, out = Path(folder), Path(prediction), Path(out)
    if not isinstance(proposals, (list, tuple)) or not proposals:
        raise ValueError("at least one proposal file is required")
    paths = [Path(path) for path in proposals]
    resolved = [path.resolve(strict=True) for path in paths]
    for i, path in enumerate(resolved):
        if any(path.samefile(previous) for previous in resolved[:i]):
            raise ValueError("duplicate proposal file")

    table_path, arrays_path = folder / "substitutions.json", folder / "deltas.npz"
    table, baseline = read_json(table_path), read_json(prediction)
    if not isinstance(table, dict):
        raise ValueError("invalid substitution table")
    if "deltas_sha256" in table and table["deltas_sha256"] != digest(arrays_path):
        raise ValueError("substitution table and matrix hashes differ")
    chars, rows, limit = table.get("charset"), table.get("lines"), table.get("limit")
    if not isinstance(chars, str) or len(chars) != len(set(chars)) or not isinstance(rows, list):
        raise ValueError("invalid substitution table")
    if (
        isinstance(limit, bool)
        or not isinstance(limit, (int, float))
        or not math.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("invalid visual limit")
    if any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in rows):
        raise ValueError("invalid substitution line ids")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate substitution line ids")
    if (
        not isinstance(baseline, dict)
        or set(baseline) != set(ids)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in baseline.items())
    ):
        raise ValueError("prediction and substitution line ids differ")
    info = {row["id"]: row for row in rows}
    for ident, text in baseline.items():
        measured = info[ident].get("text")
        if not isinstance(measured, str) or len(measured) != len(text):
            raise ValueError("prediction and substitution line lengths differ")
    models, model_audit = [], []
    for number, path in enumerate(paths, 1):
        model = read_json(path)
        if not isinstance(model, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in model.items()
        ):
            raise ValueError("proposal must map line ids to strings")
        if not set(model) & set(ids):
            raise ValueError("proposal must contain at least one matching line id")
        missing = [ident for ident in ids if ident not in model]
        mismatches = [
            dict(id=ident, expected=len(baseline[ident]), actual=len(model[ident]))
            for ident in ids
            if ident in model and len(model[ident]) != len(baseline[ident])
        ]
        model_audit.append(
            dict(
                model=number,
                sha256=digest(path),
                missing_lines=missing,
                length_mismatches=mismatches,
                extra_lines=[ident for ident in model if ident not in baseline],
            )
        )
        models.append(model)

    alphabet = {c: i for i, c in enumerate(chars)}
    output, records = {}, []
    with np.load(arrays_path, allow_pickle=False) as arrays:
        used = set()
        for ident, original in baseline.items():
            row = info[ident]
            if "array" in row:
                name = row["array"]
                if not isinstance(name, str) or name not in arrays or name in used:
                    raise ValueError("duplicate or missing substitution matrix")
                used.add(name)
                matrix = np.asarray(arrays[name], dtype=float)
            elif not original:
                matrix = np.empty((0, len(chars)))
            else:
                raise ValueError("missing substitution matrix")
            if (
                matrix.shape != (len(original), len(chars))
                or np.isnan(matrix).any()
                or (matrix < 0).any()
            ):
                raise ValueError("invalid substitution matrix")
            valid = [
                (number, model[ident])
                for number, model in enumerate(models, 1)
                if ident in model and len(model[ident]) == len(original)
            ]
            selected = list(original)
            positions = []
            for pos, before in enumerate(original):
                counts = Counter(text[pos] for _, text in valid)
                majority = next(
                    (
                        char
                        for char, count in counts.items()
                        if count >= 2 and count > len(models) / 2
                    ),
                    None,
                )
                if majority is None:
                    continue
                count = counts[majority]
                sources = [number for number, text in valid if text[pos] == majority]
                if majority not in alphabet:
                    cost, reason = None, "outside_charset"
                else:
                    value = float(matrix[pos, alphabet[majority]])
                    if not math.isfinite(value):
                        cost, reason = None, "unsupported_or_unsampled"
                    elif value > limit:
                        cost, reason = value, "above_limit"
                    else:
                        cost = value
                        reason = "unchanged" if majority == before else "accepted"
                        selected[pos] = majority
                positions.append(
                    dict(
                        position=pos + 1,
                        before=before,
                        proposed=majority,
                        votes=count,
                        voters=sources,
                        cost=cost,
                        reason=reason,
                    )
                )
            output[ident] = "".join(selected)
            records.append(
                dict(id=ident, original=original, selected=output[ident], positions=positions)
            )
    audit = dict(
        prediction_sha256=digest(prediction),
        substitutions_sha256=digest(table_path),
        deltas_sha256=digest(arrays_path),
        limit=float(limit),
        model_count=len(models),
        proposals=model_audit,
        lines=records,
    )
    fresh(out)
    write_json(out / "prediction.json", output)
    write_json(out / "audit.json", audit)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("proposals", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run_consensus(args.run, args.prediction, args.proposals, args.out)


if __name__ == "__main__":
    main()
