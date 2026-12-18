"""Load frozen point readings, bound word substitutions and choose compatible edits."""

import math
from pathlib import Path

import numpy as np

from .layout_review import FIELDS
from .layouts import load as load_layouts
from .links import load_clues
from .workflow import digest, read_json

PUNCTUATION = "，。？！（）：；【】、"


def selected_costs(pred, review, meta, matrices):
    """Only use the layout that actually won the preceding full-line comparison."""
    lines = []
    for row, meta_row, paths in zip(review["lines"], meta["lines"], matrices, strict=True):
        key = row["id"]
        if key != meta_row["id"] or row["selected"] != pred.get(key):
            raise ValueError("layout review and prediction differ")
        selection = row.get("path", 1)
        if type(selection) is not int or not 1 <= selection <= len(paths):
            raise ValueError("unknown layout selection")
        if row.get("candidates"):
            if not any(
                c["text"] == row["selected"] and c["path"] == selection for c in row["candidates"]
            ):
                raise ValueError("selected layout is missing")
        elif row["selected"] != row["original"] or selection != 1:
            raise ValueError("unverified layout change")
        matrix = paths[selection - 1].copy()
        if (matrix < 0).any():
            raise ValueError("negative visual costs")
        matrix[matrix > 21] = np.inf
        lines.append((key, 3 * np.log1p(matrix / 3)))
    return lines


def load_inputs(folder, reading):
    """Bind one phase or layout score table to its downstream machine prediction."""
    folder, reading = Path(folder), Path(reading)
    prediction = read_json(reading / "prediction.json")
    bound = dict(
        prediction=digest(reading / "prediction.json"), scores=digest(folder / "scores.npz")
    )
    if (folder / "layouts.json").is_file():
        mode = "point"
        bound.update(table=digest(folder / "layouts.json"), review=digest(reading / "review.json"))
        audit = read_json(reading / "review.json")
        if (
            audit["inputs"]["layouts"] != bound["table"]
            or audit["inputs"]["scores"] != bound["scores"]
            or audit["prediction_sha256"] != bound["prediction"]
        ):
            raise ValueError("layout review hash mismatch")
        meta, matrices = load_layouts(folder)
        chars = meta["charset"]
        lines = selected_costs(prediction, audit, meta, matrices)
    else:
        mode = "samples"
        bound.update(table=digest(folder / "clues.json"), review=digest(reading / "audit.json"))
        audit = read_json(reading / "audit.json")
        info = read_json(folder / "clues.json")
        if (
            info.get("mode") != "phase"
            or info.get("inputs", {}).get("source") != audit.get("inputs")
            or info.get("scores_sha256") != bound["scores"]
            or audit.get("prediction") != bound["prediction"]
            or audit.get("phase") != {"clues.json": bound["table"], "scores.npz": bound["scores"]}
        ):
            raise ValueError("phase review hash mismatch")
        rows, chars, matrices = load_clues(folder)
        lines = []
        for row, matrix in zip(rows, matrices, strict=True):
            for slot, values in zip(row["slots"], matrix, strict=True):
                allowed = set(slot["chars"])
                values[[c not in allowed for c in chars]] = np.inf
            lines.append((row["id"], matrix))
    if (
        not lines
        or {k for k, _ in lines} != set(prediction)
        or any(not isinstance(prediction[k], str) or len(prediction[k]) != len(m) for k, m in lines)
    ):
        raise ValueError("prediction IDs or lengths differ from the measurement")
    return (
        mode,
        {k: prediction[k] for k, _ in lines},
        chars,
        np.vstack([m for _, m in lines]),
        bound,
    )


def prepare(pred, chars, costs, vocab, mode):
    """Lock field boundaries and out-of-table originals before forming spans."""
    if mode not in {"point", "samples"}:
        raise ValueError("expected point or samples")
    text = "".join(pred.values())
    if (
        not text
        or not chars
        or costs.shape != (len(text), len(chars))
        or np.isnan(costs).any()
        or (costs < 0).any()
        or len(set(chars)) != len(chars)
    ):
        raise ValueError("invalid character table")
    long = any(len(row) >= 32 for row in pred.values())
    keep = [
        k
        for k, c in enumerate(chars)
        if c in vocab and ("\u4e00" <= c <= "\u9fff" or (long and c in PUNCTUATION))
    ]
    alpha = "".join(chars[i] for i in keep)
    index = {c: i for i, c in enumerate(alpha)}
    matrix = costs[:, keep].astype(float)
    for j, c in enumerate(alpha):
        if c in PUNCTUATION:
            matrix[:, j] += 0.55
    tokens = []
    offset = []
    end = np.zeros(len(text), dtype=int)
    start = 0
    for s in pred.values():
        protected = {start + i for hit in FIELDS.finditer(s) for i in range(*hit.span())}
        stop = start + len(s)
        right = stop
        for pos in range(stop - 1, start - 1, -1):
            c = text[pos]
            if (
                c not in index
                or c in "【】"
                or pos in protected
                or not np.isfinite(matrix[pos, index[c]])
            ):
                right = pos
            else:
                end[pos] = right
        for c in s:
            offset.append(len(tokens))
            tokens.append(vocab.get(c.lower(), vocab["[UNK]"]))
        if len(s) < 32:
            tokens.append(vocab["。" if long else "[SEP]"])
        start = stop
    return dict(
        text=text,
        seq=np.array(tokens),
        off=np.array(offset),
        end=end,
        alpha=alpha,
        token=np.array([vocab[c] for c in alpha], dtype=int),
        M=matrix,
        weights=(1.3, 2.0) if mode == "samples" else (0.6, 1.1),
    )


def supported(item, mode):
    """Two search traces may share evidence. The sample route also requires an ink gain."""
    return len(item["source"]) >= 2 and (mode != "samples" or item["cost"] <= -1.0)


def skipped_proposals(pred, raw, mode, ranked):
    """Account for proposals that never reached causal scoring, by line and position."""
    locations = [(key, pos + 1) for key, text in pred.items() for pos in range(len(text))]
    scored = {(x["i"], x["new"]) for x in ranked}
    skipped = []
    for item in raw:
        i = item["i"]
        if (i, item["new"]) in scored:
            continue
        key, position = locations[i]
        if len(item["source"]) < 2:
            reason = "support"
        elif not supported(item, mode):
            reason = "visual"
        else:
            reason = "masked"
        skipped.append(dict(**item, id=key, position=position, reason=reason))
    return skipped


def local_gain(item, scores):
    """Use all edited positions and half the clipped gain on nearby, unchanged positions."""
    pairs = list(zip(item["old"], item["new"], strict=True))
    diff = {i for i, (a, b) in enumerate(pairs) if a != b}
    changed = [(old, new) for j, old, new in scores if j in diff]
    if (
        not diff
        or len(changed) != len(diff)
        or {j for j, _, _ in scores if j in diff} != diff
        or not all(math.isfinite(old) and math.isfinite(new) for _, old, new in scores)
    ):
        raise ValueError("missing or invalid masked scores")
    side = sum(max(-5, min(5, new - old)) for j, old, new in scores if j not in diff)
    gain = sum(new - old for old, new in changed) + 0.5 * side
    return dict(masked=float(gain), floor=float(min(v for _, v in changed)), count=len(diff))


def compare(pred, candidates, deltas, *, margin):
    """Validate each proposed replacement and measure gain on the same frozen string."""
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be nonnegative")
    text = "".join(pred.values())
    rows = {}
    start = 0
    for key, line in pred.items():
        rows.update({j: (key, start) for j in range(start, start + len(line))})
        start += len(line)
    ranked = []
    for c, delta in zip(candidates, deltas, strict=True):
        i = c["i"]
        j = i + len(c["new"])
        if (
            i not in rows
            or rows.get(j - 1) != rows[i]
            or text[i:j] != c["old"]
            or len(c["old"]) != len(c["new"])
        ):
            raise ValueError("edits must stay inside their original line")
        gain = 0.5 * (c["masked"] + float(delta)) - c["cost"]
        if not math.isfinite(gain):
            raise ValueError("non-finite language score")
        key, base = rows[i]
        required = margin + 0.75 * (c["count"] - 1)
        ranked.append(
            dict(
                **c,
                id=key,
                position=i - base + 1,
                causal=float(delta),
                gain=gain,
                required=required,
            )
        )
    return ranked


def select(pred, candidates, deltas, *, margin=3.0, second=False):
    """Prefer large local gains. Leave at least one original position between edits."""
    ranked = compare(pred, candidates, deltas, margin=margin)
    text = "".join(pred.values())
    out = list(text)
    locked = set()
    for item in sorted(ranked, key=lambda c: -c["gain"]):
        i = item["i"]
        j = i + len(item["new"])
        if (
            min(item["masked"], item["causal"]) < 1
            or item["floor"] < -5
            or item["gain"] < item["required"]
            or (
                second
                and (item["floor"] < math.log(0.1) or item["causal"] < margin * item["count"])
            )
        ):
            item["decision"] = "weak"
        elif locked.intersection(range(i - 1, j + 1)):
            item["decision"] = "nearby"
        else:
            locked.update(range(i, j))
            item["decision"] = "apply"
            out[i:j] = item["new"]
    result = {}
    start = 0
    for key, line in pred.items():
        result[key] = "".join(out[start : start + len(line)])
        start += len(line)
    return result, ranked
