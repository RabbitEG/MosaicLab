"""Supersampled glyph observations for point-sampled mosaic experiments."""

import math

import numpy as np
from point_mixture import atlas_for

# Limit both persistent output and temporary arrays, including sparse wide inputs.
_MAX_OUTPUT = 256 * 1024 * 1024
_MAX_TEMP = 64 * 1024 * 1024


def render(face, chars, size, u, v):
    """Render 4x coverage at 77 possible quarter-pixel shifts per point.

    The result has axes (vertical shift, horizontal shift, point, character).
    Vertical shifts cover -3..3 and horizontal shifts -5..5 quarter pixels.
    Each output pixel is the rounded mean of a 4 by 4 raster window.
    """
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, float)):
        raise ValueError("font size must be positive and finite")
    if not math.isfinite(size) or size <= 0 or size > 10000:
        raise ValueError("font size must be positive, finite, and at most 10000")
    if not isinstance(chars, (str, list, tuple)) or not chars:
        raise ValueError("characters must be a nonempty sequence")
    if any(not isinstance(c, str) or len(c) != 1 for c in chars):
        raise ValueError("each character must be a single Unicode character")

    coords = []
    for coord in (u, v):
        try:
            raw = np.asarray(coord)
            if raw.dtype.kind not in "iuf" or raw.ndim != 1:
                raise ValueError
            vals = raw.astype(np.float64)
            if not np.isfinite(vals).all() or np.any(np.abs(vals) > 1_000_000):
                raise ValueError
            if np.any(vals != np.floor(vals)):
                raise ValueError
            coords.append(vals.astype(np.int64))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("point coordinates must be finite integer-valued vectors") from exc
    u, v = coords
    if not len(u) or len(u) != len(v):
        raise ValueError("coordinate vectors must be nonempty and have the same length")
    if 77 * len(u) * len(chars) > _MAX_OUTPUT:
        raise ValueError("rendered result exceeds the 256 MiB limit")

    # atlas_for adds a pixel on the low side and two on the high side.
    xs = [int(4 * u.min() - 5), int(4 * u.max() + 8)]
    ys = [int(4 * v.min() - 3), int(4 * v.max() + 6)]
    atlas_area = (xs[1] - xs[0] + 4) * (ys[1] - ys[0] + 4)
    # Transposed atlas, advanced index, uint16 window and rolling windows.
    bytes_per_char = 2 * atlas_area + len(u) * (140 * 3 + 98 * 2 + 77 * 4)
    batch = min(384, _MAX_TEMP // bytes_per_char)
    if batch < 1:
        raise ValueError("point span or point count exceeds temporary memory limit")
    result = np.empty((7, 11, len(u), len(chars)), dtype=np.uint8)
    for start in range(0, len(chars), batch):
        subset = chars[start : start + batch]
        atlas, supported, ox, oy = atlas_for(face, subset, 4 * size, "none", xs, ys)
        if not supported.all():
            raise ValueError("font is missing one or more characters")
        atlas = np.ascontiguousarray(atlas.transpose(1, 2, 0))
        win = atlas[
            4 * v[:, None, None] - oy + np.arange(-3, 7)[None, :, None],
            4 * u[:, None, None] - ox + np.arange(-5, 9)[None, None, :],
        ].astype(np.uint16)
        vertical = win[:, :7].copy()
        for j in range(1, 4):
            vertical += win[:, j : j + 7]
        total = vertical[:, :, :11].copy()
        for j in range(1, 4):
            total += vertical[:, :, j : j + 11]
        result[:, :, :, start : start + len(subset)] = ((total + 8) // 16).transpose(1, 2, 0, 3)
    return result
