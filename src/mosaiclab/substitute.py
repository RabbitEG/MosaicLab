"""Single-character interventions on a frozen joint-decoder path.

Subtract the glyph under test and compare all glyphs of compatible width
against the remaining ink. Every other glyph is held fixed, including the
one sharing either border. No language scores or transcript are used.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from .joint import FontBank, Layout, _observations, _Projection
from .workflow import digest, fresh, read_json, resolve, write_json


def replacements(
    image, box, grid, mode, bg, fg, bank, layout, path, *, tolerance=0.5, gain_sweep=None
):
    """Return per-position relative visual costs in original alphabet order."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("width tolerance must be nonnegative")
    text = path["text"]
    if len(text) != len(path["x"]) or not text:
        raise ValueError("glyphs and pen positions must agree")
    step = grid["step"]
    obs, x0, ys = _observations(image, box, step, grid["origin"], bg, fg)
    proj = _Projection(bank, layout, obs, ys, step, mode)
    try:
        index = {(c, k >= len(bank.chars)): k for k, c in enumerate(proj.text)}
        spaced = set(path.get("spaced", []))
        letters = []
        # Build the residual of the entire line once.
        residual = proj.obs.copy()
        for pos, (c, x) in enumerate(zip(text, path["x"])):
            gap = pos in spaced
            letter = index[c, gap]
            tick = round((x - x0 - (layout.gap if gap else 0)) * layout.phases)
            col, phase = divmod(tick, proj.period)
            start = proj.pad + col
            if start < 0 or start + proj.cols > len(residual):
                raise ValueError("glyph falls outside line")
            residual[start : start + proj.cols] -= proj.project(phase)[letter]
            letters.append((letter, gap, start, phase))
        costs = np.full((len(text), len(bank.chars)), np.inf)
        for pos, (letter, gap, start, phase) in enumerate(letters):
            use = proj.valid & (abs(proj.widths - proj.widths[letter]) <= tolerance)
            use &= (np.arange(len(proj.ids)) >= len(bank.chars)) == gap
            if not use.any():
                raise ValueError("original character missing from font")
            masks = proj.project(phase)
            base = residual[start : start + proj.cols]
            errors = base + masks[letter] - masks[use]
            if proj.shrink:
                for edge in proj.edges:
                    offset = edge + proj.pad - start
                    if 0 <= offset < proj.cols:
                        col = errors[:, offset]
                        col -= proj.shrink * col.mean(1, keepdims=True)
            if gain_sweep is not None:
                # The projection and edge shrink are linear in glyph ink.
                # Rerender the entire line under a multiplicative ink change.
                target = proj.obs[start : start + proj.cols].copy()
                if proj.shrink:
                    for edge in proj.edges:
                        offset = edge + proj.pad - start
                        if 0 <= offset < proj.cols:
                            target[offset] -= proj.shrink * target[offset].mean()
                for factor, winners in gain_sweep.items():
                    scaled = errors * factor + target * (1.0 - factor)
                    values = np.square(scaled).sum((1, 2))
                    best = proj.ids[use][np.flatnonzero(values == values.min())]
                    winners.append("".join(bank.chars[t] for t in best))
            vals = np.square(errors).sum((1, 2))
            costs[pos, proj.ids[use]] = (vals - vals.min()) / (2 * layout.sigma**2)
        return costs
    finally:
        proj.clear()


def select_path(row, chosen):
    """Match a reranked prediction to one measured layout, before any edits."""
    if not isinstance(chosen, str):
        raise ValueError("预测必须是字符串")
    if not chosen and not row["candidates"]:
        return None
    symbols = {
        s["position"]: {m["character"] for m in s["matches"]} for s in row.get("symbols", [])
    }
    for candidate in row["candidates"]:
        text = candidate["text"]
        if len(text) == len(chosen) and all(
            a == b or b in symbols.get(i, ()) for i, (a, b) in enumerate(zip(text, chosen))
        ):
            return candidate
    raise ValueError(f"{row['id']} 的预测不在已有排版候选中")


def run_substitute(
    job_file: Path,
    joint_file: Path,
    out: Path,
    limit=10.0,
    tolerance=0.5,
    *,
    prediction=None,
    sensitivity=0.0,
):
    """Build unrestricted matrices and an inclusive-threshold model input."""
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("limit must be nonnegative")
    if not 0 <= sensitivity < 1:
        raise ValueError("sensitivity 应在 [0, 1) 内")
    job = read_json(job_file)
    joint = read_json(joint_file)
    image = resolve(job_file.parent, job["image"])
    font = resolve(job_file.parent, job["font"])
    if any(
        digest(p) != joint[key + "_sha256"]
        for p, key in [(image, "input"), (font, "font"), (job_file, "job")]
    ):
        raise ValueError("图片、字体或排版与原测量不一致")
    chars = joint["charset"]
    bank = FontBank(font, joint["font_index"], chars)
    with Image.open(image) as src:
        im = src.convert("RGB")
    chosen = None
    if prediction is not None:
        chosen = read_json(prediction)
        if not isinstance(chosen, dict) or set(chosen) != {r["id"] for r in joint["lines"]}:
            raise ValueError("预测与排版的行号不一致")
    paths = []
    for row in joint["lines"]:
        best = row["candidates"][0] if row["candidates"] else None
        paths.append(select_path(row, chosen[row["id"]]) if chosen is not None else best)
    fresh(out)
    lines = []
    matrices = {}
    for row, winner in zip(joint["lines"], paths):
        ident = row["id"]
        item = dict(id=ident, slots=[], text="")
        lines.append(item)
        if winner is None:
            continue
        item["text"] = chosen[ident] if chosen is not None else winner["text"]
        if chosen is not None:
            item["layout_text"] = winner["text"]
            item["joint_rank"] = row["candidates"].index(winner) + 1
        layout = Layout(**row["layout"])
        sweep = None
        if sensitivity:
            sweep = {factor: [] for factor in (1 - sensitivity, 1.0, 1 + sensitivity)}
        vals = replacements(
            im,
            row["box"],
            joint["grid"],
            joint["mode"],
            row["bg"],
            row["fg"],
            bank,
            layout,
            winner,
            tolerance=tolerance,
            gain_sweep=sweep,
        )
        key = f"line_{len(lines)}"
        matrices[key] = vals
        item["array"] = key
        for i, loss in enumerate(vals):
            ids = np.flatnonzero(loss <= limit)
            ids = ids[np.argsort(loss[ids], kind="stable")]
            item["slots"].append(
                dict(
                    position=i + 1,
                    chars="".join(chars[j] for j in ids),
                    delta=loss[ids].round(5).tolist(),
                )
            )
            if sweep:
                winners = [letters[i] for letters in sweep.values()]
                item["slots"][-1].update(
                    gain_winners=winners,
                    rank_changed=len(set(winners)) > 1,
                    tied=any(len(chars_at_min) > 1 for chars_at_min in winners),
                )
    np.savez_compressed(out / "deltas.npz", **matrices)
    write_json(
        out / "substitutions.json",
        dict(
            joint_sha256=digest(joint_file),
            prediction_sha256=digest(prediction) if prediction is not None else None,
            deltas_sha256=digest(out / "deltas.npz"),
            charset=chars,
            limit=limit,
            width_tolerance=tolerance,
            sensitivity=sensitivity,
            lines=lines,
        ),
    )
