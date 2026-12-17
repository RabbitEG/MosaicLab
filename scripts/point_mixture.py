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

from mosaiclab.workflow import alphabet, digest, fresh, load_evidence, read_json, resolve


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
        pix = np.asarray(bmp.buffer, np.uint8).reshape(bmp.rows, abs(bmp.pitch))
        if bmp.pitch < 0:
            pix = pix[::-1]
        pix = pix[:, : bmp.width]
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
):
    chars = meta["charset"]
    slots = [geometry(line, image) for line in meta["lines"]]
    nonempty = [(x, y) for row in slots for x, y, obs in row if len(obs)]
    if not nonempty:
        return [np.full((len(row), len(chars)), np.inf) for row in slots]
    if not sizes or not hints or not shifts or any(h not in ("none", "light") for h in hints):
        raise ValueError("invalid configuration list")
    dxmax = max(abs(dx) for dx, _ in shifts)
    dymax = max(abs(dy) for _, dy in shifts)
    xs = np.concatenate([x for x, _ in nonempty])
    ys = np.concatenate([y for _, y in nonempty])
    xs = np.r_[xs.min() - dxmax, xs.max() + dxmax]
    ys = np.r_[ys.min() - dymax, ys.max() + dymax]
    face = _freetype().Face(str(font), index=meta.get("font_index", 0))
    # Each distinct size/hint is rendered once, shared by all lines.
    all_lines = [[] for _ in slots]
    for offset in sizes:
        for hint in hints:
            atlases = {}
            for size in {float(line["size"]) + offset for line in meta["lines"]}:
                atlases[size] = atlas_for(face, chars, size, hint, xs, ys)
            for dx, dy in shifts:
                for index, (line, row) in enumerate(zip(meta["lines"], slots, strict=True)):
                    atlas, supported, xmin, ymin = atlases[float(line["size"]) + offset]
                    matrix = np.full((len(row), len(chars)), np.inf, dtype=np.float32)
                    for j, (x, y, obs) in enumerate(row):
                        if not len(obs):
                            continue
                        predicted = sample_atlas(atlas, x, y, dx, dy, xmin, ymin)
                        loss = point_loss(predicted, obs[None, :], scale, contamination)
                        loss[~supported] = np.inf
                        matrix[j] = loss
                    all_lines[index].append(matrix)
    return [mix_scores(np.stack(scores)).astype(np.float32) for scores in all_lines]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--gray-scale", type=float, default=32.0)
    p.add_argument("--contamination", type=float, default=0.03)
    p.add_argument("--size-offsets", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    args = p.parse_args(argv)
    point_loss([0], [0], args.gray_scale, args.contamination)
    job, meta, image_path, font = validate(args.job, args.run)
    with Image.open(image_path) as im:
        green = np.asarray(im.convert("RGB"))[:, :, 1]
    scores = compute(
        meta, green, font, args.gray_scale, args.contamination, sizes=tuple(args.size_offsets)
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
