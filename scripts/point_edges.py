#!/usr/bin/env python3
"""Offline experimental edge-aware point likelihoods, without text priors."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

# Load the adjacent standalone helper even when invoked from outside the source tree.
_spec = importlib.util.spec_from_file_location(
    "point_mixture", Path(__file__).with_name("point_mixture.py")
)
_pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pm)

GAMMAS = (0.65, 0.8, 1.0, 1.25, 1.55)
SCALES = (8.0, 16.0, 28.0)
MODELS = tuple((g, s) for g in GAMMAS for s in SCALES)


def fixed_weights():
    w = np.array(
        [-0.5 * (math.log(g) / 0.3) ** 2 - 0.5 * (math.log(s / 16) / 0.5) ** 2 for g, s in MODELS]
    )
    return w - _pm.logsumexp(w, 0)


def log_likelihood(obs, pred, edge, scale, gamma):
    """Quantized, endpoint-censored logistic probability with a uniform outlier component."""
    p = 255 * np.power(pred / 255, gamma)
    sigma = np.sqrt(scale * scale + (0.40 * edge) ** 2)
    hi = np.clip((obs[None, :] + 0.5 - p) / sigma, -40, 40)
    lo = np.clip((obs[None, :] - 0.5 - p) / sigma, -40, 40)
    c1, c0 = 1 / (1 + np.exp(-hi)), 1 / (1 + np.exp(-lo))
    prob = np.where(obs[None, :] == 0, c1, np.where(obs[None, :] == 255, 1 - c0, c1 - c0))
    return np.log(0.98 * np.maximum(prob, 0) + 0.02 / 256).sum(axis=1)


def sample(atlas, x, y, dx, dy, xmin, ymin):
    """Reject invalid coordinates rather than allowing NumPy negative-index wraparound."""
    x0 = np.floor(x + dx - xmin).astype(int)
    y0 = np.floor(y + dy - ymin).astype(int)
    if (
        np.any(x0 < 0)
        or np.any(y0 < 0)
        or np.any(x0 + 1 >= atlas.shape[2])
        or np.any(y0 + 1 >= atlas.shape[1])
    ):
        raise ValueError("glyph sampling coordinate outside atlas")
    return _pm.sample_atlas(atlas, x, y, dx, dy, xmin, ymin).astype(np.float32)


def slots_for(line, image):
    # Validate inputs, image boundaries, and outside-cell observed ink with the shared helper.
    _pm.geometry(line, image)
    s = line["sampling"]
    pts = np.asarray(s["points"], dtype=float).reshape(-1, 4)
    r = int(s.get("sample_radius", 5))
    obs = np.asarray(
        [
            int(255 - np.median(image[int(y) - r : int(y) + r, int(x) - r : int(x) + r]))
            for _, _, x, y in pts
        ],
        np.float32,
    )
    # Match the prototype's complete advance intervals, which can overlap by a
    # fraction of a pixel when advance and rounded origins differ.
    out = []
    for j in range(line["count"]):
        origin = int(s["left"] + j * s["advance"] + 0.5)
        own = (pts[:, 0] >= origin) & (pts[:, 0] < origin + s["advance"])
        out.append((pts[own, 0] - origin, pts[own, 1] - int(s["baseline"]), obs[own]))
    return out


def compute(meta, image, font):
    chars = meta["charset"]
    slots = [slots_for(line, image) for line in meta["lines"]]
    nonempty = [(x, y) for row in slots for x, y, obs in row if len(obs)]
    if not nonempty:
        return [np.full((len(row), len(chars)), np.inf, np.float32) for row in slots]
    xs = np.concatenate([x for x, _ in nonempty])
    ys = np.concatenate([y for _, y in nonempty])
    xs = np.r_[xs.min() - 1, xs.max() + 1]
    ys = np.r_[ys.min() - 1, ys.max() + 1]
    ft = _pm._freetype()
    face = ft.Face(str(font), index=meta.get("font_index", 0))
    data = [[[] for _ in row] for row in slots]
    for hint in ("none", "light"):
        atlases = {
            size: _pm.atlas_for(face, chars, size, hint, xs, ys)
            for size in {float(line["size"]) for line in meta["lines"]}
        }
        for li, (line, row) in enumerate(zip(meta["lines"], slots, strict=True)):
            atlas, supported, xmin, ymin = atlases[float(line["size"])]
            for j, (x, y, obs) in enumerate(row):
                if not len(obs):
                    continue
                center = sample(atlas, x, y, 0, 0, xmin, ymin)
                around = np.stack(
                    [
                        sample(atlas, x, y, dx, dy, xmin, ymin)
                        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    ]
                )
                edge = np.sqrt(np.mean((around - center[None, :, :]) ** 2, axis=0))
                data[li][j].append((center, edge, supported))
    weights = fixed_weights()
    result = []
    for row, values in zip(slots, data, strict=True):
        matrix = np.full((len(row), len(chars)), np.inf, np.float32)
        for j, ((_, _, obs), hints) in enumerate(zip(row, values, strict=True)):
            if not len(obs):
                continue
            losses = []
            for gamma, scale in MODELS:
                ll = np.stack(
                    [log_likelihood(obs, center, edge, scale, gamma) for center, edge, _ in hints]
                )
                merged = _pm.logsumexp(ll, 0) - math.log(len(hints))
                merged[~np.logical_and.reduce([h[2] for h in hints])] = -np.inf
                # Preserve the prototype's float32 rounding before marginalization.
                losses.append((-merged).astype(np.float32))
            matrix[j] = -_pm.logsumexp(-np.stack(losses) + weights[:, None], 0)
        result.append(matrix)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    _, meta, image_path, font = _pm.validate(args.job, args.run)
    with Image.open(image_path) as im:
        image = np.asarray(im.convert("RGB"))[:, :, 1]
    scores = compute(meta, image, font)
    provenance = {
        "algorithm": "edge-logistic-fixed-prior-v1",
        "job_sha256": _pm.digest(args.job),
        "image_sha256": _pm.digest(image_path),
        "font_sha256": _pm.digest(font),
        "evidence_sha256": _pm.digest(args.run / "evidence.json"),
        "errors_sha256": _pm.digest(args.run / "errors.npz"),
        "parameters": {
            "gammas": GAMMAS,
            "base_scales": SCALES,
            "edge_factor": 0.4,
            "outlier_probability": 0.02,
            "likelihood": "censored quantized logistic with uniform outliers",
            "edge_neighborhood": "four axial one-pixel offsets",
            "prior": "independent log-normal",
            "gamma_center": 1.0,
            "gamma_log_sd": 0.3,
            "scale_center": 16,
            "scale_log_sd": 0.5,
            "hints": ["none", "light"],
        },
        "line_ids": [line["id"] for line in meta["lines"]],
        "numpy_version": np.__version__,
        "freetype_version": ".".join(map(str, _pm._freetype().version())),
    }
    _pm.fresh(args.out)
    np.savez_compressed(
        args.out / "edges.npz",
        **{str(i): a for i, a in enumerate(scores)},
        charset=np.asarray(meta["charset"]),
        line_ids=np.asarray(provenance["line_ids"]),
    )
    (args.out / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
