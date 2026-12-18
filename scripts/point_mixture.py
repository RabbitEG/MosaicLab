#!/usr/bin/env python3
"""Experimental point-vector ranking. No language model or answer input."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from mosaiclab.bitmap import bitmap_pixels
from mosaiclab.workflow import alphabet, digest, fresh, load_evidence, read_json, resolve

MATRIX_ELEMENT_LIMIT = 30_000_000


def _freetype():
    try:
        import freetype
    except ImportError as exc:
        raise ImportError(
            "Point mixture rendering requires the optional freetype-py package"
        ) from exc
    return freetype


def logsumexp(a, axis):
    maximum = np.max(a, axis=axis, keepdims=True)
    finite = np.isfinite(maximum)
    offset = np.where(finite, maximum, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = offset + np.log(np.exp(a - offset).sum(axis=axis, keepdims=True))
    return np.squeeze(value, axis=axis)


def point_loss(predicted, observed, scale=32.0, contamination=0.03):
    """Sum a bounded, uncalibrated Cauchy-like loss over sample points."""
    if not math.isfinite(scale) or scale <= 0 or not 0 < contamination < 1:
        raise ValueError("scale must be positive and contamination must lie in (0, 1)")
    delta = np.abs(np.asarray(predicted, float) - np.asarray(observed, float))
    return -np.log((1 - contamination) / (1 + (delta / scale) ** 2) + contamination).sum(axis=-1)


def mix_scores(losses):
    """Average likelihood across configurations; configurations with inf remain in denominator."""
    losses = np.asarray(losses)
    if losses.ndim < 1 or not len(losses):
        raise ValueError("at least one configuration required")
    return -logsumexp(-losses, axis=0) + math.log(len(losses))


def adaptive_weights(support, prior, support_factor=0.35):
    """Return normalized configuration log weights for each held-out line."""
    weights_by_line = []
    for i in range(len(support)):
        weights = prior.copy()
        if support_factor:
            for j, evidence in enumerate(support):
                if i != j:
                    weights += support_factor * evidence
        if not np.isfinite(weights).any():
            weights = prior.copy()
        weights -= logsumexp(weights, axis=0)
        weights_by_line.append(weights)
    return weights_by_line


def adaptive_scores(all_lines, log_prior, support_factor=0.35):
    """Mix each line using configuration support from the other lines only.

    Each input has shape (configurations, positions, characters). A position
    with no supported character in any configuration contributes no support.
    """
    prior = np.asarray(log_prior, dtype=float)
    if prior.ndim != 1 or not len(prior) or not np.isfinite(prior).all():
        raise ValueError("configuration priors must be finite and nonempty")
    if not math.isfinite(support_factor) or support_factor < 0:
        raise ValueError("support factor must be finite and nonnegative")
    lines = [np.asarray(line) for line in all_lines]
    support = []
    for line in lines:
        if line.ndim != 3 or line.shape[0] != len(prior) or not line.shape[2]:
            raise ValueError("invalid configuration loss shape")
        if np.isnan(line).any() or np.isneginf(line).any() or (line < 0).any():
            raise ValueError("losses must be nonnegative or positive infinity")
        observed = np.isfinite(line).any(axis=(0, 2))
        mass = logsumexp(-line[:, observed, :], axis=2) - math.log(line.shape[2])
        support.append(mass.sum(axis=1))
    result = []
    for line, weights in zip(lines, adaptive_weights(support, prior, support_factor), strict=True):
        scores = -logsumexp(weights[:, None, None] - line, axis=0)
        result.append(np.maximum(scores, 0).astype(np.float32))
    return result


def validate(jobpath, run):
    jobpath = Path(jobpath).resolve(strict=True)
    run = Path(run).resolve(strict=True)
    job = read_json(jobpath)
    meta, errors = load_evidence(run)
    if job.get("mode") != "samples" or meta.get("mode") != "samples":
        raise ValueError("job and run must use samples mode")
    image = resolve(jobpath.parent, job["image"])
    font = resolve(jobpath.parent, job["font"])
    for name, path in [("job", jobpath), ("input", image), ("font", font)]:
        if meta.get(name + "_sha256") != digest(path):
            raise ValueError(f"{name} hash mismatch")
    chars = alphabet(job, jobpath.parent)
    if chars != meta.get("charset") or len(chars) != meta.get("charset_size"):
        raise ValueError("charset differs from evidence or has invalid length")
    rows = job.get("lines", [])
    if len(rows) != len(meta["lines"]) or len(errors) != len(rows):
        raise ValueError("line count mismatch")
    seen = set()
    for row, line in zip(rows, meta["lines"], strict=True):
        ident = row.get("id")
        if not isinstance(ident, str) or not ident.strip() or ident in seen:
            raise ValueError("line IDs must be unique nonempty strings")
        seen.add(ident)
        for key in ("id", "box", "count", "sampling"):
            if row.get(key) != line.get(key):
                raise ValueError(f"line {ident} {key} mismatch")
        if row.get("size", job.get("size")) != line.get("size"):
            raise ValueError(f"line {ident} size mismatch")
    if job.get("font_index", 0) != meta.get("font_index", 0):
        raise ValueError("font index mismatch")
    with Image.open(image) as img:
        if list(img.size) != meta.get("image_size"):
            raise ValueError("image dimensions mismatch")
    return job, meta, image, font


def geometry(line, image):
    """Use entire nominal advance cells as in the prototype; duplicates are rejected."""
    s = line["sampling"]
    points = np.asarray(s["points"], dtype=float)
    if points.size == 0:
        points = np.empty((0, 4))
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError("sampling points must be finite [canvas_x,canvas_y,image_x,image_y]")
    if np.any(points[:, 2:] != np.floor(points[:, 2:])):
        raise ValueError("image sample positions must be integral")
    left, baseline, advance = (float(s[k]) for k in ("left", "baseline", "advance"))
    if not all(map(math.isfinite, (left, baseline, advance))) or advance <= 0:
        raise ValueError("invalid geometry")
    radius = int(s.get("sample_radius", 5))
    if radius < 1:
        raise ValueError("sample radius must be positive")
    observed = []
    for _, _, xf, yf in points:
        x, y = int(xf), int(yf)
        if x < radius or y < radius or x + radius > image.shape[1] or y + radius > image.shape[0]:
            raise ValueError("sample square outside image")
        observed.append(
            int(255 - np.median(image[y - radius : y + radius, x - radius : x + radius]))
        )
    observed = np.asarray(observed)
    origins = np.array([int(left + j * advance + 0.5) for j in range(line["count"])])
    # A point is assigned to one cell only, using the next rounded origin as boundary.
    bounds = np.r_[origins, origins[-1] + advance]
    owner = np.searchsorted(bounds, points[:, 0], side="right") - 1
    owner[(points[:, 0] < bounds[0]) | (points[:, 0] >= bounds[-1])] = -1
    if np.any(observed[owner == -1] != 0):
        raise ValueError("non-white observation outside nominal character cells")
    return [
        (
            points[owner == j, 0] - origins[j],
            points[owner == j, 1] - int(baseline),
            observed[owner == j],
        )
        for j in range(line["count"])
    ]


def atlas_for(face, chars, size, hint, xs, ys):
    """Rasterize into just the bounding box of the requested glyph sample locations."""
    if size <= 0 or not math.isfinite(size):
        raise ValueError("font size must be positive")
    if size == int(size):
        face.set_pixel_sizes(0, int(size))
    else:
        face.set_char_size(0, round(size * 64), 72, 72)
    ft = _freetype()
    flags = ft.FT_LOAD_RENDER | (
        ft.FT_LOAD_NO_HINTING if hint == "none" else ft.FT_LOAD_TARGET_LIGHT
    )
    xmin, xmax = math.floor(min(xs)) - 1, math.floor(max(xs)) + 2
    ymin, ymax = math.floor(min(ys)) - 1, math.floor(max(ys)) + 2
    atlas = np.zeros((len(chars), ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    supported = np.zeros(len(chars), dtype=bool)
    for k, char in enumerate(chars):
        if not face.get_char_index(ord(char)):
            continue
        supported[k] = True
        face.load_char(char, flags)
        glyph, bmp = face.glyph, face.glyph.bitmap
        if not bmp.rows or not bmp.width:
            continue
        pix = bitmap_pixels(bmp)
        gx, gy = glyph.bitmap_left, -glyph.bitmap_top
        x1, x2 = max(gx, xmin), min(gx + bmp.width, xmax + 1)
        y1, y2 = max(gy, ymin), min(gy + bmp.rows, ymax + 1)
        if x1 < x2 and y1 < y2:
            atlas[k, y1 - ymin : y2 - ymin, x1 - xmin : x2 - xmin] = pix[
                y1 - gy : y2 - gy, x1 - gx : x2 - gx
            ]
    return atlas, supported, xmin, ymin


def sample_atlas(atlas, x, y, dx, dy, xmin, ymin):
    xf, yf = x + dx - xmin, y + dy - ymin
    x0, y0 = np.floor(xf).astype(int), np.floor(yf).astype(int)
    fx, fy = xf - x0, yf - y0
    return (
        atlas[:, y0, x0] * (1 - fx) * (1 - fy)
        + atlas[:, y0, x0 + 1] * fx * (1 - fy)
        + atlas[:, y0 + 1, x0] * (1 - fx) * fy
        + atlas[:, y0 + 1, x0 + 1] * fx * fy
    )


def compute(
    meta,
    image,
    font,
    scale=32.0,
    contamination=0.03,
    sizes=(-1.0, 0.0, 1.0),
    shifts=((0.0, 0.0), (-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5)),
    hints=("none", "light"),
    adapt=False,
):
    chars = meta["charset"]
    slots = [geometry(line, image) for line in meta["lines"]]
    nonempty = [(x, y) for row in slots for x, y, obs in row if len(obs)]
    if not nonempty:
        return [np.full((len(row), len(chars)), np.inf) for row in slots]
    if not sizes or not hints or not shifts or any(h not in ("none", "light") for h in hints):
        raise ValueError("invalid configuration list")
    gammas = (1.0, 0.8, 1.3) if adapt else (1.0,)
    config_count = len(sizes) * len(hints) * len(shifts) * len(gammas)
    streaming = config_count * sum(len(row) for row in slots) * len(chars) > MATRIX_ELEMENT_LIMIT
    dxmax = max(abs(dx) for dx, _ in shifts)
    dymax = max(abs(dy) for _, dy in shifts)
    xs = np.concatenate([x for x, _ in nonempty])
    ys = np.concatenate([y for _, y in nonempty])
    xs = np.r_[xs.min() - dxmax, xs.max() + dxmax]
    ys = np.r_[ys.min() - dymax, ys.max() + dymax]
    face = _freetype().Face(str(font), index=meta.get("font_index", 0))

    def configurations():
        # Each distinct size/hint is rendered once per pass, shared by all lines.
        for offset in sizes:
            for hint in hints:
                atlases = {}
                for size in {float(line["size"]) + offset for line in meta["lines"]}:
                    atlases[size] = atlas_for(face, chars, size, hint, xs, ys)
                for dx, dy in shifts:
                    matrices = [
                        [np.full((len(row), len(chars)), np.inf, dtype=np.float32) for row in slots]
                        for _ in gammas
                    ]
                    for index, (line, row) in enumerate(zip(meta["lines"], slots, strict=True)):
                        atlas, supported, xmin, ymin = atlases[float(line["size"]) + offset]
                        for j, (x, y, obs) in enumerate(row):
                            if not len(obs):
                                continue
                            predicted = sample_atlas(atlas, x, y, dx, dy, xmin, ymin)
                            for k, gamma in enumerate(gammas):
                                adjusted = (
                                    predicted if gamma == 1 else 255 * (predicted / 255) ** gamma
                                )
                                loss = point_loss(adjusted, obs[None, :], scale, contamination)
                                loss[~supported] = np.inf
                                matrices[k][index][j] = loss
                    for gamma, group in zip(gammas, matrices, strict=True):
                        prior = -0.5 * (
                            offset**2 + float(dx != 0 or dy != 0) + (math.log(gamma) / 0.26) ** 2
                        )
                        yield prior, group

    if not streaming:
        all_lines = [[] for _ in slots]
        priors = []
        for prior, group in configurations():
            priors.append(prior)
            for scores, matrix in zip(all_lines, group, strict=True):
                scores.append(matrix)
        if adapt:
            return adaptive_scores([np.stack(scores) for scores in all_lines], priors)
        return [
            np.maximum(mix_scores(np.stack(scores)), 0).astype(np.float32) for scores in all_lines
        ]

    weights = None
    if adapt:
        priors = []
        masses = [[] for _ in slots]
        for prior, group in configurations():
            priors.append(prior)
            for line_masses, matrix in zip(masses, group, strict=True):
                line_masses.append(logsumexp(-matrix, axis=1) - math.log(len(chars)))
        support = []
        for line_masses in masses:
            mass = np.stack(line_masses)
            observed = np.isfinite(mass).any(axis=0)
            support.append(mass[:, observed].sum(axis=1))
        weights = adaptive_weights(support, np.asarray(priors, dtype=float))

    accumulators = [np.full((len(row), len(chars)), -np.inf) for row in slots]
    for config, (_, group) in enumerate(configurations()):
        for i, matrix in enumerate(group):
            log_weight = weights[i][config] if adapt else -math.log(config_count)
            accumulators[i] = np.logaddexp(accumulators[i], log_weight - matrix)
    return [np.maximum(-value, 0).astype(np.float32) for value in accumulators]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--gray-scale", type=float, default=32.0)
    p.add_argument("--contamination", type=float, default=0.03)
    p.add_argument("--size-offsets", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    p.add_argument("--adapt", action="store_true", help="weight configurations using other lines")
    args = p.parse_args(argv)
    point_loss([0], [0], args.gray_scale, args.contamination)
    job, meta, image_path, font = validate(args.job, args.run)
    with Image.open(image_path) as im:
        green = np.asarray(im.convert("RGB"))[:, :, 1]
    scores = compute(
        meta,
        green,
        font,
        args.gray_scale,
        args.contamination,
        sizes=tuple(args.size_offsets),
        adapt=args.adapt,
    )
    chars = meta["charset"]
    examples = []
    for line, mat in zip(meta["lines"], scores, strict=True):
        positions = []
        for row in mat:
            order = np.argsort(row, kind="stable")[:3]
            positions.append(
                [{"char": chars[i], "loss": float(row[i])} for i in order if np.isfinite(row[i])]
            )
        examples.append({"id": line["id"], "positions": positions})
    provenance = {
        "algorithm": "point-mixture-v1",
        "job_sha256": digest(args.job),
        "evidence_sha256": digest(args.run / "evidence.json"),
        "errors_sha256": digest(args.run / "errors.npz"),
        "image_sha256": digest(image_path),
        "font_sha256": digest(font),
        "charset_sha256": hashlib.sha256(chars.encode("utf-8")).hexdigest(),
        "line_ids": [line["id"] for line in meta["lines"]],
        "gray_scale": args.gray_scale,
        "contamination": args.contamination,
        "adapt": args.adapt,
        "support_factor": 0.35 if args.adapt else None,
        "intensity_gammas": [1.0, 0.8, 1.3] if args.adapt else [1.0],
        "size_offsets": args.size_offsets,
        "hints": ["none", "light"],
        "shifts": [[0, 0], [-0.5, 0], [0.5, 0], [0, -0.5], [0, 0.5]],
        "freetype_version": ".".join(map(str, _freetype().version())),
        "numpy_version": np.__version__,
    }
    fresh(args.out)
    np.savez_compressed(
        args.out / "mixture.npz",
        **{str(i): a for i, a in enumerate(scores)},
        charset=np.asarray(chars),
        line_ids=np.asarray(provenance["line_ids"]),
    )
    (args.out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "examples.json").write_text(
        json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
