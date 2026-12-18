"""Switch measured width paths while keeping previously refined text where possible."""

import math
import re
from pathlib import Path

from .joint import FontBank, Layout, _observations, _Projection
from .layouts import load
from .reflow import load_job, score_layout
from .workflow import digest, fresh, write_json

FIELDS = re.compile(r"[0-9]+(?:年|月|日)|（周.）|[0-9]+、")


def variants(text, paths, matrix, index, *, limit, max_cost):
    """Yield (zero-based path, text). Every new reading must fit one whole path."""
    if not paths or any(c not in index for c in text):
        return
    first = paths[0]
    yield 0, text
    protected = {i for match in FIELDS.finditer(text) for i in range(*match.span())}
    for h, path in enumerate(paths[1:], 1):
        if path["cost"] - first["cost"] > max_cost:
            continue
        source = path["text"]
        forced = {i for i, c in enumerate(text) if matrix[h, i, index[c]] > limit}
        moved = {
            i
            for i, (x, y) in enumerate(zip(first["x"], path["x"], strict=True))
            if abs(x - y) > 0.5
        }
        ascii_slots = {i for i, c in enumerate(source) if c.isascii() or text[i].isascii()}
        seen = {text}
        for mask in (forced, forced | moved, forced | moved | ascii_slots, forced | ascii_slots):
            proposal = "".join(source[i] if i in mask else c for i, c in enumerate(text))
            if proposal in seen:
                continue
            seen.add(proposal)
            if any(proposal[i] != text[i] for i in protected):
                continue
            if all(matrix[h, i, index[c]] <= limit for i, c in enumerate(proposal)):
                yield h, proposal


def render(image, font, joint, row, plans):
    """Rerender all proposed strings with their own start, spacing and glyph advances."""
    chars = "".join(dict.fromkeys("".join(t for _, t in plans)))
    if not chars:
        return []
    grid = joint["grid"]
    bank = FontBank(font, joint["font_index"], chars)
    obs, x0, ys = _observations(
        image, row["box"], grid["step"], grid["origin"], row["bg"], row["fg"]
    )
    projection = _Projection(bank, Layout(**row["layout"]), obs, ys, grid["step"], "point")
    try:
        records = []
        for h, text in plans:
            path = row["candidates"][h]
            result = score_layout(
                projection, row["box"], x0, text, path, joint["width_first"].get("half_end", False)
            )
            if result is None:
                continue
            drift = max(abs(x - y) for x, y in zip(result["x"], path["x"], strict=True))
            records.append(
                dict(
                    path=h + 1,
                    text=text,
                    drift=drift,
                    cost_delta=path["cost"] - row["candidates"][0]["cost"],
                    visual=result["visual"],
                    width=result["width"],
                    half_end=result["half_end"],
                )
            )
        return records
    finally:
        projection.clear()


def rank(records, scores, margin):
    """Positive gains must pay for beam, ink and width regressions before selection."""
    if not records or records[0]["path"] != 1 or len(records) != len(scores):
        raise ValueError("missing reference layout or mismatched scores")
    if not math.isfinite(margin) or margin < 0 or not all(map(math.isfinite, scores)):
        raise ValueError("invalid language score or margin")
    reference = records[0]
    evaluated = []
    for row, score in zip(records, scores, strict=True):
        loss = sum(max(0.0, row[key] - reference[key]) for key in ("visual", "width"))
        delta = float(score - scores[0])
        gain = delta - loss - max(0.0, row["cost_delta"])
        if not math.isfinite(gain):
            raise ValueError("non-finite joint gain")
        evaluated.append(dict(**row, language_delta=delta, gain=gain))
    winner = max(evaluated, key=lambda r: r["gain"])
    if winner["gain"] < margin:
        winner = evaluated[0]
    return winner, evaluated


def prepare(folder, prediction, limit, max_cost, context_chars):
    if not all(math.isfinite(n) and n >= 0 for n in (limit, max_cost)):
        raise ValueError("thresholds must be finite and nonnegative")
    if type(context_chars) is not int or context_chars < 0:
        raise ValueError("context must be nonnegative")
    meta, matrices = load(folder)
    files = meta["inputs"]
    joint, pred, image, font = load_job(
        Path(files["job"]["path"]), Path(files["joint"]["path"]), prediction
    )
    index = {c: j for j, c in enumerate(meta["charset"])}
    history = ""
    rows = []
    for row, line, matrix in zip(joint["lines"], meta["lines"], matrices, strict=True):
        key = row["id"]
        text = pred[key]
        plans = list(
            variants(text, line["candidates"], matrix, index, limit=limit, max_cost=max_cost)
        )
        candidates = []
        if len(plans) > 1:
            measured = render(image, font, joint, row, plans)
            if measured and measured[0]["path"] == 1:
                candidates = [c for c in measured if c["drift"] <= meta["tolerance"]]
                if not candidates or candidates[0]["path"] != 1:
                    candidates = []
        rows.append(
            dict(
                id=key,
                original=text,
                context=history[-context_chars:] if context_chars else "",
                candidates=candidates,
            )
        )
        history += text + ("\n" if len(text) < 32 else "")
    return rows


def run(
    folder,
    prediction,
    out,
    score_batches,
    *,
    limit=21.0,
    max_cost=5.0,
    context_chars=90,
    margin=4.0,
):
    """The scorer receives only same-image text and returns (score lists, audit info)."""
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    rows = prepare(folder, prediction, limit, max_cost, context_chars)
    requests = [
        ([c["text"] + "\n" for c in r["candidates"]], r["context"])
        for r in rows
        if len(r["candidates"]) > 1
    ]
    scores, model = score_batches(requests) if requests else ([], None)
    if len(scores) != len(requests):
        raise ValueError("missing or surplus score batches")
    batches = iter(scores)
    result = {}
    for row in rows:
        selected = row["original"]
        if len(row["candidates"]) > 1:
            winner, row["candidates"] = rank(row["candidates"], next(batches), margin)
            selected = winner["text"]
            row["path"] = winner["path"]
        row["selected"] = selected
        result[row["id"]] = selected
    fresh(out)
    write_json(out / "prediction.json", result)
    write_json(
        out / "review.json",
        dict(
            inputs=dict(
                layouts=digest(folder / "layouts.json"),
                scores=digest(folder / "scores.npz"),
                prediction=digest(prediction),
            ),
            options=dict(
                limit=limit, max_cost=max_cost, context_chars=context_chars, margin=margin
            ),
            model=model,
            lines=rows,
            prediction_sha256=digest(out / "prediction.json"),
        ),
    )
    return result
