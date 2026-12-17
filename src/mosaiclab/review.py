"""Review proposed fixed-length changes against existing substitution costs."""

import argparse
import math
from pathlib import Path

import numpy as np

from .workflow import digest, fresh, read_json, write_json

_PLACEHOLDERS = frozenset("?？□*")


def _cost(matrix, position, index, char):
    if char not in index or position >= len(matrix):
        return None
    value = float(matrix[position, index[char]])
    return value if math.isfinite(value) else None


def run_review(run: Path, proposals: Path, out: Path, limit=1.0):
    """Accept a whole proposed line only when every changed position passes."""
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("limit must be finite and nonnegative")
    prediction_path = run / "prediction.json"
    table_path = run / "substitute" / "substitutions.json"
    matrix_path = run / "substitute" / "deltas.npz"
    prediction = read_json(prediction_path)
    proposed = read_json(proposals)
    table = read_json(table_path)
    if "deltas_sha256" in table and table["deltas_sha256"] != digest(matrix_path):
        raise ValueError("substitution table and matrix hashes differ")
    if not isinstance(prediction, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in prediction.items()
    ):
        raise ValueError("prediction must map line ids to strings")
    if not isinstance(proposed, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in proposed.items()
    ):
        raise ValueError("proposals must map line ids to strings")
    if not set(proposed) <= set(prediction):
        raise ValueError("proposals contain unknown line ids")
    chars = table.get("charset")
    rows = table.get("lines")
    if not isinstance(chars, str) or len(set(chars)) != len(chars) or not isinstance(rows, list):
        raise ValueError("invalid substitution table")
    if any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in rows):
        raise ValueError("invalid substitution line ids")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(prediction):
        raise ValueError("prediction and substitution line ids differ")
    index = {char: i for i, char in enumerate(chars)}
    info = {row["id"]: row for row in rows}
    output, records = {}, []
    with np.load(matrix_path, allow_pickle=False) as arrays:
        for key, original in prediction.items():
            row = info[key]
            measured = row.get("text")
            if not isinstance(measured, str) or len(measured) != len(original):
                raise ValueError(f"{key}: prediction and substitution lengths differ")
            if "array" in row:
                if not isinstance(row["array"], str) or row["array"] not in arrays:
                    raise ValueError(f"{key}: missing substitution matrix")
                matrix = np.asarray(arrays[row["array"]], dtype=float)
            elif not original:
                matrix = np.empty((0, len(chars)))
            else:
                raise ValueError(f"{key}: missing substitution matrix")
            if (
                matrix.shape != (len(original), len(chars))
                or np.isnan(matrix).any()
                or (matrix < 0).any()
            ):
                raise ValueError(f"{key}: invalid substitution matrix")
            candidate = proposed.get(key)
            changes = []
            if candidate is None:
                decision = "no_proposal"
            elif len(candidate) != len(original):
                decision = "rejected"
                for i in range(max(len(original), len(candidate))):
                    before = original[i] if i < len(original) else None
                    after = candidate[i] if i < len(candidate) else None
                    if before != after:
                        changes.append(
                            dict(
                                position=i + 1,
                                before=before,
                                after=after,
                                before_cost=_cost(matrix, i, index, before),
                                after_cost=_cost(matrix, i, index, after),
                                reasons=["length_mismatch"],
                            )
                        )
            else:
                for i, (before, after) in enumerate(zip(original, candidate)):
                    if before == after:
                        continue
                    before_cost = _cost(matrix, i, index, before)
                    after_cost = _cost(matrix, i, index, after)
                    reasons = []
                    if before not in index:
                        reasons.append("before_not_in_charset")
                    elif before_cost is None:
                        reasons.append("before_not_finite")
                    if after in _PLACEHOLDERS:
                        reasons.append("placeholder")
                    if after not in index:
                        reasons.append("after_not_in_charset")
                    elif after_cost is None:
                        reasons.append("after_not_finite")
                    elif after_cost > limit:
                        reasons.append("above_limit")
                    changes.append(
                        dict(
                            position=i + 1,
                            before=before,
                            after=after,
                            before_cost=before_cost,
                            after_cost=after_cost,
                            reasons=reasons or ["within_limit"],
                        )
                    )
                decision = (
                    "unchanged"
                    if not changes
                    else "accepted"
                    if all(c["reasons"] == ["within_limit"] for c in changes)
                    else "rejected"
                )
            output[key] = candidate if decision == "accepted" else original
            records.append(
                dict(
                    id=key,
                    decision=decision,
                    original=original,
                    proposal=candidate,
                    changes=changes,
                )
            )
    audit = dict(
        prediction_sha256=digest(prediction_path),
        proposals_sha256=digest(proposals),
        substitutions_sha256=digest(table_path),
        deltas_sha256=digest(matrix_path),
        limit=float(limit),
        lines=records,
    )
    fresh(out)
    write_json(out / "prediction.json", output)
    write_json(out / "audit.json", audit)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=float, default=1.0)
    args = parser.parse_args(argv)
    run_review(args.run, args.proposal, args.out, args.limit)


if __name__ == "__main__":
    main()
