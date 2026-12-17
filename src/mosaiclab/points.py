"""Compare glyphs against manually supplied point-sampling geometry.

Coordinates for the original rendering and for the provided image may differ.
No ground truth or language model is used by this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def match_points(
    image: Image.Image,
    *,
    chars: str,
    font: str,
    size: int,
    count: int,
    sampling: dict,
    font_index: int = 0,
) -> np.ndarray:
    """Return max ink discrepancy per position and character, range 0..255.

    ``sampling`` contains ``points``, each [canvas_x, canvas_y, image_x,
    image_y], ``left``, ``baseline``, ``advance``, and optional
    ``sample_radius`` (default 5). Image coordinates are pixels and original
    canvas coordinates describe the unscaled glyph layout. The green channel
    median in the 2*radius square is used. Ink is 255 minus that value.
    Unsupported glyphs and positions without active sample points yield inf.

    Independent candidate matching is invalid when a point is affected by
    glyphs at more than one position, so that situation raises ValueError.
    """
    try:
        import freetype as ft
    except ImportError as exc:
        raise ImportError("Point matching requires the optional freetype-py package") from exc
    hints = sampling.get("hints", ["none"]) if isinstance(sampling, dict) else ["none"]
    if (
        not isinstance(hints, list)
        or not hints
        or any(h not in ("none", "light", "normal") for h in hints)
    ):
        raise ValueError("sampling.hints must list none, light or normal")
    if len(set(hints)) != len(hints):
        raise ValueError("duplicate hinting modes")
    if len(hints) > 1:
        # This is a permissive union, not a globally consistent rendering.
        # Each backend must independently pass geometry validation.
        return np.minimum.reduce(
            [
                match_points(
                    image,
                    chars=chars,
                    font=font,
                    size=size,
                    count=count,
                    sampling={**sampling, "hints": [hint]},
                    font_index=font_index,
                )
                for hint in hints
            ]
        )
    flags = ft.FT_LOAD_RENDER
    if hints[0] == "none":
        flags |= ft.FT_LOAD_NO_HINTING
    elif hints[0] == "light":
        flags |= ft.FT_LOAD_TARGET_LIGHT
    if not isinstance(image, Image.Image):
        raise ValueError("image must be a PIL image")
    if not isinstance(chars, str) or not chars or len(set(chars)) != len(chars):
        raise ValueError("chars must be a non-empty string of unique characters")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("font size must be a positive integer")
    if not isinstance(font_index, int) or font_index < 0:
        raise ValueError("font_index must be a non-negative integer")
    try:
        left = float(sampling["left"])
        baseline = float(sampling["baseline"])
        advance = float(sampling["advance"])
        radius = int(sampling.get("sample_radius", 5))
        p = np.asarray(sampling["points"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid point-sampling configuration") from exc
    if (
        not np.isfinite([left, baseline, advance]).all()
        or advance <= 0
        or radius < 1
        or p.ndim != 2
        or p.shape[1] != 4
        or not len(p)
    ):
        raise ValueError("invalid point-sampling geometry")
    try:
        pf = p.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("points must be integral coordinates") from exc
    if not np.isfinite(pf).all() or not np.array_equal(pf, np.floor(pf)):
        raise ValueError("points must be integral coordinates")
    p = pf.astype(np.int64)
    green = np.asarray(image.convert("RGB"))[:, :, 1]
    h, w = green.shape
    if (
        (p[:, 2] < radius) | (p[:, 2] + radius > w) | (p[:, 3] < radius) | (p[:, 3] + radius > h)
    ).any():
        raise ValueError("a sample square falls outside the image")
    observed = np.array(
        [
            int(255 - np.median(green[y - radius : y + radius, x - radius : x + radius]))
            for _, _, x, y in p
        ],
        dtype=np.int16,
    )
    if not Path(font).is_file():
        raise FileNotFoundError(font)
    face = ft.Face(str(font), index=font_index)
    face.set_pixel_sizes(0, size)
    # Store sampled glyph values instead of full atlas bitmaps.
    sampled = np.zeros((count, len(chars), len(p)), dtype=np.uint8)
    supported = np.zeros(len(chars), dtype=bool)
    for index, char in enumerate(chars):
        if not face.get_char_index(ord(char)):
            continue
        supported[index] = True
        face.load_char(char, flags)
        glyph = face.glyph
        bmp = glyph.bitmap
        if not bmp.rows or not bmp.width:
            continue
        pitch = abs(bmp.pitch)
        pixels = np.asarray(bmp.buffer, dtype=np.uint8).reshape(bmp.rows, pitch)
        if bmp.pitch < 0:
            pixels = pixels[::-1]
        pixels = pixels[:, : bmp.width]
        for pos in range(count):
            origin = int(left + pos * advance + 0.5)
            x = p[:, 0] - origin - glyph.bitmap_left
            y = p[:, 1] - int(baseline) + glyph.bitmap_top
            inside = (x >= 0) & (x < bmp.width) & (y >= 0) & (y < bmp.rows)
            sampled[pos, index, inside] = pixels[y[inside], x[inside]]
    affected = np.any(sampled, axis=1)
    overlapping = np.flatnonzero(affected.sum(axis=0) > 1)
    if overlapping.size:
        raise ValueError(
            f"sample points affected by multiple character positions: {overlapping.tolist()}"
        )
    active = affected.sum(axis=0) != 0
    if np.any(observed[~active] != 0):
        raise ValueError("some sample points have ink that no candidate position can explain")
    result = np.full((count, len(chars)), np.inf)
    for pos, used in enumerate(affected):
        if used.any():
            delta = np.abs(sampled[pos, :, used].astype(np.int16) - observed[used, None])
            result[pos, :] = delta.max(axis=0)
            result[pos, ~supported] = np.inf
    return result
