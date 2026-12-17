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


def replacements(image, box, grid, mode, bg, fg, bank, layout, path, *, tolerance=0.5):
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
            vals = np.square(errors).sum((1, 2))
            costs[pos, proj.ids[use]] = (vals - vals.min()) / (2 * layout.sigma**2)
        return costs
    finally:
        proj.clear()


def run_substitute(job_file: Path, joint_file: Path, out: Path, limit=10.0, tolerance=0.5):
    """Build unrestricted matrices and an inclusive-threshold model input."""
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("limit must be nonnegative")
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
    fresh(out)
    lines = []
    matrices = {}
    for row in joint["lines"]:
        ident = row["id"]
        item = dict(id=ident, slots=[], text="")
        lines.append(item)
        if not row["candidates"]:
            continue
        winner = row["candidates"][0]
        item["text"] = winner["text"]
        layout = Layout(**row["layout"])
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
    np.savez_compressed(out / "deltas.npz", **matrices)
    write_json(
        out / "substitutions.json",
        dict(
            joint_sha256=digest(joint_file),
            charset=chars,
            limit=limit,
            width_tolerance=tolerance,
            lines=lines,
        ),
    )
