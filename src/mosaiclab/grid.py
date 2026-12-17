"""Estimate an integer grid from the concentration of image edges.

This is a proposal generator. It does not identify mosaic regions or infer the
sampling algorithm. Cropping boxes are expressed in full-image coordinates.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image


def _regions(image: Image.Image, boxes: Iterable[tuple[int, int, int, int]] | None):
    width, height = image.size
    regions = [(0, 0, width, height)] if boxes is None else list(boxes)
    if not regions:
        raise ValueError("Provide at least one nonempty region")
    for region in regions:
        if len(region) != 4 or any(
            isinstance(value, bool) or int(value) != value for value in region
        ):
            raise ValueError("A region must contain four integer coordinates")
        left, top, right, bottom = map(int, region)
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Region {region!r} falls outside the image or is empty")
        if right - left < 2 or bottom - top < 2:
            raise ValueError("A region must be at least 2 by 2 pixels")
        yield left, top, right, bottom


def _fractional_estimate(horizontal_edges, vertical_edges, min_step, max_step):
    # Use a spectral phase estimate when integer alignment has weak support.
    # Binning by integer residues cannot model a resized noninteger grid.
    xs = np.flatnonzero(horizontal_edges)
    ys = np.flatnonzero(vertical_edges)
    wx = horizontal_edges[xs] / horizontal_edges.sum()
    wy = vertical_edges[ys] / vertical_edges.sum()
    candidates = []
    for step in np.arange(min_step, max_step + 0.001, 0.025):
        x = np.dot(wx, np.exp((2j * np.pi / step) * xs))
        y = np.dot(wy, np.exp((2j * np.pi / step) * ys))
        candidates.append((float(step * abs(x) * abs(y)), float(step), x, y))
    score, step, x, y = max(candidates, key=lambda c: c[0])
    return {
        "step": round(step, 3),
        "origin": [
            round(float((np.angle(axis) * step / (2 * np.pi)) % step), 3) for axis in (x, y)
        ],
        "score": score,
        "edge_coherence": [float(abs(x)), float(abs(y))],
    }


def estimate_grid(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]] | None = None,
    min_step: int = 3,
    max_step: int = 48,
) -> dict:
    """Propose a single integer-pixel square grid and alternatives.

    An edge at x or y belongs to the residue class of the *right/bottom*
    pixel. Thus ``origin`` identifies block starts in the full image, even
    when the input boxes begin elsewhere. The returned ``confidence`` is a
    descriptive heuristic for edge concentration, not a calibrated
    probability. Results can be misleading when the ROI includes ordinary
    text, repeated UI lines, multiple grids, or image scaling. The caller
    should inspect alternatives and the underlying image.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image")
    if (
        isinstance(min_step, bool)
        or isinstance(max_step, bool)
        or not isinstance(min_step, int)
        or not isinstance(max_step, int)
        or min_step < 2
        or max_step < min_step
    ):
        raise ValueError("Require integer 2 <= min_step <= max_step")
    regions = list(_regions(image, boxes))
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    horizontal_edges = np.zeros(image.width, dtype=np.float64)
    vertical_edges = np.zeros(image.height, dtype=np.float64)
    for left, top, right, bottom in regions:
        crop = rgb[top:bottom, left:right]
        horizontal_edges[left + 1 : right] += np.abs(np.diff(crop, axis=1)).mean(axis=2).sum(axis=0)
        vertical_edges[top + 1 : bottom] += np.abs(np.diff(crop, axis=0)).mean(axis=2).sum(axis=1)
    total_x = float(horizontal_edges.sum())
    total_y = float(vertical_edges.sum())
    if total_x < 1e-9 or total_y < 1e-9:
        raise ValueError("No usable edges in both directions in the selected regions")

    candidates = []
    for step in range(min_step, max_step + 1):
        hist_x = np.bincount(
            np.arange(image.width) % step, weights=horizontal_edges, minlength=step
        )
        hist_y = np.bincount(np.arange(image.height) % step, weights=vertical_edges, minlength=step)
        ox, oy = int(np.argmax(hist_x)), int(np.argmax(hist_y))
        fraction_x = float(hist_x[ox] / total_x)
        fraction_y = float(hist_y[oy] / total_y)
        # s*f_x*f_y prefers the fundamental over its divisors and multiples
        # on well-sampled regular grids. Edge distributions can be uneven.
        score = step * fraction_x * fraction_y
        candidates.append(
            {
                "step": step,
                "origin": [ox, oy],
                "score": score,
                "edge_fraction_x": fraction_x,
                "edge_fraction_y": fraction_y,
            }
        )

    # Lossless block images may have much stronger edges every other cell.
    # Prefer a lattice explaining *every* transition over such harmonics.
    def priority(result):
        exact = min(result["edge_fraction_x"], result["edge_fraction_y"]) >= 1 - 1e-10
        return (not exact, -result["score"], result["step"])

    candidates.sort(key=priority)
    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None
    # Uniformly distributed edges have 1/s of their energy in any phase.
    base = 1.0 / best["step"]
    strength = min(
        1.0,
        max(
            0.0,
            (min(best["edge_fraction_x"], best["edge_fraction_y"]) - base) / (1 - base),
        ),
    )
    separation = 1.0 if second is None else max(0.0, 1 - second["score"] / best["score"])
    confidence = float(np.clip(strength * (0.5 + 0.5 * separation), 0, 1))
    warnings = []
    if boxes is None:
        warnings.append("No regions supplied. Ordinary image content may dominate the estimate.")
    if confidence < 0.3:
        warnings.append(
            "Weak or ambiguous periodic signal. Inspect candidates and mark tighter regions."
        )
    if best["step"] in (min_step, max_step):
        warnings.append("Best grid size is at the search boundary. Consider expanding the range.")
    if second and second["score"] >= best["score"] * 0.8:
        warnings.append("Competing grid sizes have similar scores. Check divisors and multiples.")
    if (
        max(right - left for left, top, right, bottom in regions) < 3 * best["step"]
        or max(bottom - top for left, top, right, bottom in regions) < 3 * best["step"]
    ):
        warnings.append("Selected regions span fewer than three cells in at least one direction.")
    result = {
        "step": best["step"],
        "origin": best["origin"],
        "confidence": confidence,
        "alternatives": candidates[:10],
        "warnings": warnings,
    }
    if confidence < 0.3:
        fractional = _fractional_estimate(horizontal_edges, vertical_edges, min_step, max_step)
        result["fractional_alternative"] = fractional
        if (
            min(fractional["edge_coherence"]) > 0.35
            and abs(fractional["step"] - best["step"]) > 0.1
        ):
            warnings.append(
                "A noninteger grid has stronger spectral support. Integer output may be wrong after scaling; inspect fractional_alternative."
            )
    return result
