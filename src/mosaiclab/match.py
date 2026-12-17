"""Render candidate characters and compare them to a mosaic.

Scores are uncalibrated error units. Smaller values fit the forward model
better, but are not probabilities. The mean model approximates adjacent
character ink at cells straddling character boundaries.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_CHUNK = 512


def _mask_key(face, ch):
    mask = face.getmask(ch)
    return mask.size, bytes(mask)


@lru_cache(maxsize=8)
def _atlas(font, size, index, chars):
    """Build a bounded dictionary slice. Cache keys include font mtime and size."""
    path, _, _ = font
    face = ImageFont.truetype(path, size, index=index)
    missing = _mask_key(face, chr(0x10FFFF))
    supported = np.array([_mask_key(face, c) != missing for c in chars], dtype=bool)
    glyphs = np.zeros((len(chars), size, size), dtype=np.uint8)
    for k, ch in enumerate(chars):
        if not supported[k]:
            continue
        image = Image.new("L", (size, size))
        ImageDraw.Draw(image).text((0, round(size * 0.86)), ch, font=face, anchor="ls", fill=255)
        glyphs[k] = np.array(image)
    glyphs = np.ascontiguousarray(glyphs.transpose(1, 2, 0), dtype=np.float32) / 255.0
    integrals = np.pad(glyphs.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    return glyphs, integrals, supported


def match(
    image: Image.Image,
    *,
    box: tuple[int, int, int, int],
    count: int,
    chars: str,
    font: str,
    size: int,
    step: int,
    origin: tuple[int, int],
    mode: str,
    bg: int,
    fg: int,
    font_index: int = 0,
    shift: int = 1,
    edges: list[int] | None = None,
) -> np.ndarray:
    """Compare each character to a line.

    Box uses full-image coordinates with exclusive right/bottom edges.
    Origin locates the grid in full-image coordinates, equivalent modulo step.
    Mode is mean or point. Background and foreground are green intensities.

    Return a float array with shape (count, len(chars)). Finite values are
    integer-valued ceil(1000 * sqrt(loss)). Unsupported glyphs and positions
    with no usable samples are infinite. Optional edges give the measured
    character origins plus the right boundary. Glyphs retain their em size.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image")
    if len(box) != 4 or any(not isinstance(x, int) for x in box):
        raise ValueError("box must contain four integer coordinates")
    left, top, right, bottom = box
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("box must be inside the image and have positive area")
    if not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")
    custom = edges is not None
    if edges is None:
        edges = [left + round((right - left) * j / count) for j in range(count + 1)]
    elif (
        len(edges) != count + 1
        or any(type(v) is not int for v in edges)
        or edges[0] != left
        or edges[-1] != right
        or any(b <= a for a, b in zip(edges, edges[1:]))
    ):
        raise ValueError("edges must be increasing full-image x coordinates from left to right")
    if not isinstance(chars, str) or not chars:
        raise ValueError("chars must be a nonempty string")
    if not isinstance(size, int) or size <= 0 or size > 512:
        raise ValueError("size must be an integer between 1 and 512")
    if not isinstance(step, int) or step <= 0:
        raise ValueError("step must be a positive integer")
    if (
        len(origin) != 2
        or any(not isinstance(x, int) for x in origin)
        or not isinstance(shift, int)
        or shift < 0
        or shift > 10
    ):
        raise ValueError("origin must be two integers and shift must be in 0..10")
    if mode not in ("point", "mean"):
        raise ValueError("mode must be 'point' or 'mean'")
    if not (0 <= bg <= 255 and 0 <= fg <= 255 and fg != bg):
        raise ValueError("bg and fg must be distinct intensities between 0 and 255")
    fontpath = Path(font).expanduser().resolve(strict=True)
    stat = fontpath.stat()
    fontkey = (str(fontpath), stat.st_mtime_ns, stat.st_size)

    raw = np.asarray(image.crop(box).convert("RGB"), dtype=np.float32)[:, :, 1]
    normalized = np.clip(np.rint(255 - (raw - bg) * 238 / (fg - bg)), 17, 255).astype("uint8")
    ink = (255.0 - normalized.astype(np.float32)) / 238.0
    ox, oy = origin
    grid_y = np.arange(top - (top - oy) % step, bottom, step) - top
    grid_x = np.arange(left - (left - ox) % step, right, step) - left
    observed = ink[np.ix_(grid_y.clip(0), grid_x.clip(0))]
    output = np.full((count, len(chars)), np.inf, dtype=np.float64)

    # Bound each cached atlas for large font sizes.
    chunk = max(1, min(_CHUNK, 12_000_000 // ((size + 1) ** 2 * 8)))
    for start in range(0, len(chars), chunk):
        portion = chars[start : start + chunk]
        glyph, integral, supported = _atlas(fontkey, size, font_index, portion)
        if not supported.any():
            continue
        for position in range(count):
            x = edges[position] - left
            width = min(size, edges[position + 1] - edges[position]) if custom else size
            best = np.full(len(portion), np.inf)
            for dy in range(-shift, shift + 1):
                for dx in range(-shift, shift + 1):
                    X, Y = np.meshgrid(grid_x - x - dx, grid_y - dy)
                    if mode == "point":
                        valid = (X >= 0) & (X < width) & (Y >= 0) & (Y < size)
                        if not valid.any():
                            continue
                        predicted = glyph[Y[valid], X[valid]]
                        weights = np.ones_like(X[valid], dtype=np.float32)[:, None]
                    else:
                        x0, x1 = X.clip(0, width), (X + step).clip(0, width)
                        y0, y1 = Y.clip(0, size), (Y + step).clip(0, size)
                        valid = ((x1 - x0) >= step * 0.48) & (y1 > y0)
                        if not valid.any():
                            continue
                        x0, x1, y0, y1 = (v[valid] for v in (x0, x1, y0, y1))
                        predicted = (
                            integral[y1, x1]
                            - integral[y1, x0]
                            - integral[y0, x1]
                            + integral[y0, x0]
                        ) / (step * step)
                        extra = ((step - (x1 - x0)) * (y1 - y0) / (step * step)).astype(np.float32)
                        extra[
                            (x0 == 0) & (position == 0) | (x1 == width) & (position == count - 1)
                        ] = 0
                        predicted += 0.26 * extra[:, None]
                        weights = ((x1 - x0).astype(np.float32)[:, None] / step) ** 2
                    target = observed[valid, None]
                    scale = ((weights * predicted * target).sum(0) + 0.002) / (
                        (weights * predicted**2).sum(0) + 0.002
                    )
                    residual = (target - predicted * scale.clip(0.76, 1.35)) ** 2
                    loss = (weights * residual).sum(0) / max(0.1, weights.sum()) + (
                        0.00035 if mode == "point" else 0.00003
                    ) * (dx * dx + dy * dy)
                    best = np.minimum(best, loss)
            best[~supported] = np.inf
            output[position, start : start + len(portion)] = np.ceil(1000 * np.sqrt(best))
    return output
