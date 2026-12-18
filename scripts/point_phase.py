"""Re-rank aligned, sparse black-on-white sample rows using coherent subpixel shifts."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import point_mixture as pm  # noqa: E402
from context_local import load_inputs  # noqa: E402
from phase_raster import render  # noqa: E402

from mosaiclab.workflow import digest, fresh, read_json, write_json  # noqa: E402

OFFSETS = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0)
GAMMAS = (0.8, 1.0, 1.25)
FREQ_WEIGHT = 0.65


def shifts(left, advance, count):
    """Group coincident horizontal pens, preserving the mass of the underlying grid."""
    index = np.arange(count)
    base = left + index * advance
    integer = np.floor(base + 0.5)
    mass = {(0,) * count: 4.0}
    for dx in np.arange(-6, 7) / 8:
        for da in np.arange(-4, 5) / 16:
            weight = math.exp(-0.5 * ((dx / 0.5) ** 2 + (da / 0.125) ** 2))
            for scale in (1, 2, 4):
                pen = np.floor((base + dx + index * da) * scale + 0.5) / scale
                diff = tuple(np.rint(4 * (integer - pen)).astype(int))
                if max(map(abs, diff)) <= 5:
                    mass[diff] = mass.get(diff, 0.0) + weight
    weights = np.array(list(mass.values()))
    return np.array(list(mass)) + 5, np.log(weights / weights.sum())


def held_out(support, prior):
    """Normalize over configurations, excluding each target row's own support."""
    prefix = np.zeros_like(support)
    prefix[..., 1:] = np.cumsum(support[..., :-1], axis=-1)
    prefix[..., :-1] += np.cumsum(support[..., :0:-1], axis=-1)[..., ::-1]
    log_weights = 0.5 * prefix + prior[..., None]
    flat = log_weights.reshape(-1, support.shape[-1])
    return np.exp(log_weights - pm.logsumexp(flat, axis=0))


def tables():
    """Look up a bounded score for a single pair of observed and predicted ink values."""
    ink = np.arange(256, dtype=float)
    return [
        0.004 + 0.996 / (1 + ((ink[:, None] - 255 * (ink / 255) ** gamma) / 15) ** 2)
        for gamma in GAMMAS
    ]


def config(groups, left, advance, size, log_freq):
    lengths = [len(group) for group in groups]
    if not lengths or not min(lengths) or len(lengths) > 64 or sum(lengths) > 256:
        raise ValueError("expected 1..64 nonempty lines and at most 256 positions")
    if not (1 < size <= 512 and 0 <= left <= 1e6 and 1 <= advance <= 1024):
        raise ValueError("invalid nominal size, left or advance")
    slots = [slot for group in groups for slot in group]
    if any(not 1 <= len(y) <= 64 for x, y, obs in slots):
        raise ValueError("each position needs 1..64 observed points")
    if not np.isfinite(log_freq).all():
        raise ValueError("non-finite character prior")
    return lengths, slots


def scores(face, chars, groups, left, advance, size, log_freq):
    """Two raster passes bound RAM independently of the number of font sizes."""
    lengths, slots = config(groups, left, advance, size, log_freq)
    if np.shape(log_freq) != (len(chars),):
        raise ValueError("character prior length mismatch")
    u, v, obs = map(np.concatenate, zip(*slots, strict=True))
    starts = np.cumsum([0] + [len(x) for x, _, _ in slots[:-1]])
    lines = np.cumsum([0] + lengths[:-1])
    row = np.repeat(np.arange(len(groups)), lengths)
    columns = np.concatenate([np.arange(n) for n in lengths])
    offsets, prior_x = shifts(left, advance, max(lengths))
    phase = offsets[:, columns]
    index = np.arange(len(slots))
    log_p = FREQ_WEIGHT * np.asarray(log_freq, float)
    freq = np.exp(log_p - pm.logsumexp(log_p, 0))
    curves = tables()
    params = (len(OFFSETS), len(GAMMAS), 7)
    support = np.empty((*params, len(phase), len(groups)))
    prior = np.empty((*params, len(phase)))

    def likelihood(raster, lookup):
        # Float64 products are safe down to the 64-point contamination floor.
        return np.multiply.reduceat(lookup[obs[:, None], raster], starts, axis=0)

    for i, offset in enumerate(OFFSETS):
        raster = render(face, chars, size + offset, u, v)
        for j, curve in enumerate(curves):
            for y in range(7):
                prior[i, j, y] = prior_x - 0.5 * (
                    ((y - 3) / 2) ** 2 + (offset / 0.8) ** 2 + (math.log(GAMMAS[j]) / 0.25) ** 2
                )
                mass = np.empty((11, len(slots)))
                for x in range(11):
                    lik = likelihood(raster[y, x], curve)
                    mass[x] = np.log(np.einsum("ij,j->i", lik, freq))
                support[i, j, y] = np.add.reduceat(mass[phase, index], lines, axis=1)
        del raster

    weights = held_out(support, prior)
    # Collapse global pen configurations that sample one column at the same offset.
    packed = np.zeros((*params, 11, len(slots)))
    for k, r in enumerate(row):
        for x in np.unique(phase[:, k]):
            packed[..., x, k] = weights[..., phase[:, k] == x, r].sum(-1)
    total = np.zeros((len(slots), len(chars)))
    for i, offset in enumerate(OFFSETS):
        raster = render(face, chars, size + offset, u, v)
        for j, curve in enumerate(curves):
            for y in range(7):
                for x in range(11):
                    w = packed[i, j, y, x]
                    if w.max() >= 1e-10:
                        total += w[:, None] * likelihood(raster[y, x], curve)
        del raster
    loss = -np.log(total)
    if not np.isfinite(loss).all():
        raise ValueError("invalid sample likelihood")
    loss -= loss.min(axis=1, keepdims=True)
    return np.split(loss, lines[1:]), len(phase)


def observations(meta, image):
    lines = meta["lines"]
    if (
        not lines
        or len(lines) > 64
        or any(type(r["count"]) is not int or not 1 <= r["count"] <= 256 for r in lines)
        or sum(r["count"] for r in lines) > 256
    ):
        raise ValueError("expected 1..64 nonempty lines and at most 256 positions")
    params = set()
    groups = []
    for line in lines:
        s = line["sampling"]
        params.add((float(s["left"]), float(s["advance"]), float(line["size"])))
        if not float(s["baseline"]).is_integer():
            raise ValueError("expected integer baselines")
        points = s["points"]
        if not points or any(not isinstance(p, (list, tuple)) or len(p) != 4 for p in points):
            raise ValueError("expected nonempty sample points with four coordinates each")
        if len({tuple(p[:2]) for p in points}) != len(points) or len(
            {tuple(p[2:]) for p in points}
        ) != len(points):
            raise ValueError("duplicate sample positions")
        groups.append(pm.geometry(line, image))
    if len(params) != 1:
        raise ValueError("all lines must share left, advance and size")
    return groups, *params.pop()


def export(rows, chars, matrices, log_freq, top, out, audit):
    """Preserve all costs and keep a separate frequency-ranked shortlist per position."""
    fresh(out)
    records = []
    for row, matrix in zip(rows, matrices, strict=True):
        slots = []
        for i, values in enumerate(matrix, 1):
            indices = np.argsort(values - FREQ_WEIGHT * log_freq, kind="stable")[:top]
            slots.append(
                dict(
                    position=i,
                    count=len(indices),
                    chars="".join(chars[k] for k in indices),
                    errors=values[indices].tolist(),
                )
            )
        records.append(dict(id=row["id"], slots=slots, limit=float(matrix.max()), spans=[]))
    np.savez_compressed(
        out / "scores.npz",
        charset=chars,
        line_ids=[r["id"] for r in rows],
        log_freq=log_freq,
        **{str(i): m for i, m in enumerate(matrices)},
    )
    write_json(
        out / "clues.json",
        dict(
            mode="phase",
            inputs=audit,
            scores_sha256=digest(out / "scores.npz"),
            lines=records,
            top=top,
            frequency_weight=FREQ_WEIGHT,
            offsets=OFFSETS,
            gammas=GAMMAS,
        ),
    )


def run(folder, out, top=600):
    if type(top) is not int or top < 1:
        raise ValueError("top must be positive")
    rows, chars, _, _, _, samples, hashes = load_inputs(folder)
    if not samples:
        raise ValueError("expected samples route")
    _, meta, image, font = pm.validate(folder / "job.json", folder / "reading/fixed")
    if chars != meta["charset"] or [(r["id"], len(r["slots"])) for r in rows] != [
        (line["id"], line["count"]) for line in meta["lines"]
    ]:
        raise ValueError("clues do not match the fixed run")
    info = read_json(folder / "clues/clues.json")["inputs"]
    if any(info.get(k) for k in ("terms", "topic_counts")):
        raise ValueError("expected topic-free clues")
    with np.load(folder / "clues/scores.npz", allow_pickle=False) as z:
        freq = np.asarray(z["log_freq"], dtype=float)
    with Image.open(image) as im:
        groups, left, advance, size = observations(meta, np.asarray(im.convert("RGB"))[:, :, 1])
    ft = pm._freetype()
    face = ft.Face(str(font), index=meta.get("font_index", 0))
    matrices, n = scores(face, chars, groups, left, advance, size, freq)
    export(
        rows,
        chars,
        matrices,
        freq,
        top,
        out,
        dict(
            source=hashes,
            corpus=info.get("corpus"),
            legacy=info.get("legacy"),
            image=digest(image),
            font=digest(font),
            configurations=n,
            numpy=np.__version__,
            freetype=list(ft.version()),
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--top", type=int, default=600)
    run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
