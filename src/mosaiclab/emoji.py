"""Compare a mosaic against locally supplied colour emoji font glyphs.

This module returns visual matches, not calibrated probabilities. A colour font
usually contains glyphs from a particular platform and does not encode every
emoji sequence in its character map.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font_characters(font):
    """Enumerate the font's single-codepoint Unicode mappings."""
    try:
        import freetype
    except ImportError as exc:
        raise ImportError("install mosaiclab[points] for font enumeration") from exc
    face = freetype.Face(str(Path(font).resolve(strict=True)))
    code, glyph = face.get_first_char()
    result = []
    while glyph:
        if 0x20 <= code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF:
            result.append(chr(code))
        code, glyph = face.get_next_char(code, glyph)
    return "".join(result)


@lru_cache(maxsize=4)
def glyphs(font, characters, native_size=109):
    """Render the caller-supplied character map to RGBA at native strike size."""
    face = ImageFont.truetype(str(Path(font).resolve(strict=True)), native_size)
    out = []
    for c in characters:
        image = Image.new("RGBA", (160, 140))
        ImageDraw.Draw(image).text((0, 0), c, font=face, embedded_color=True)
        out.append(image.crop((0, 0, 136, 128)))
    return out


def match_emoji(
    image,
    *,
    region,
    grid_step,
    font,
    sizes,
    positions,
    bg=(47, 47, 48),
    characters=None,
    native_size=109,
    limit=20,
    mode="mean",
):
    """Return the best colour-contrast matches for every supplied font glyph.

    Region bounds must lie on whole grid cells and contain the entire footprint
    of every candidate. Positions are absolute coordinates. `sizes` gives the
    resized glyph canvas dimensions. Each glyph gets one minimum loss over the
    supplied geometric hypotheses. Scores compare red-blue and green-blue
    channel differences in each block, which suppresses neutral adjacent text.
    """
    if characters is None:
        characters = font_characters(font)
    if not characters or len(set(characters)) != len(characters):
        raise ValueError("characters must be unique and nonempty")
    left, top, right, bottom = region
    if grid_step <= 0 or any(v % grid_step for v in region):
        raise ValueError("region must use whole grid cells")
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("region must lie inside image")
    if not sizes or not positions or limit < 1:
        raise ValueError("sizes, positions and limit must be nonempty")
    if mode not in ("mean", "point"):
        raise ValueError("mode must be mean or point")
    step = grid_step
    pixels = np.asarray(image.convert("RGB").crop(region), dtype=np.float32)
    observed = (
        pixels.reshape((bottom - top) // step, step, (right - left) // step, step, 3).mean((1, 3))
        if mode == "mean"
        else pixels[::step, ::step]
    )
    target = observed[..., :2] - observed[..., 2:3]
    bg = np.asarray(bg, dtype=np.float32)
    rendered = glyphs(str(font), characters, native_size)
    result = []
    for char, glyph in zip(characters, rendered):
        best = (float("inf"), None, None)
        for width, height in sizes:
            if width <= 0 or height <= 0:
                raise ValueError("candidate dimensions must be positive")
            scaled = np.asarray(
                glyph.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32
            )
            alpha = scaled[..., 3:4] / 255
            col = scaled[..., :3] * alpha + bg * (1 - alpha)
            contrast = col[..., :2] - col[..., 2:3]
            for x, y in positions:
                if x < left or y < top or x + width > right or y + height > bottom:
                    continue
                plane = np.zeros((bottom - top, right - left, 2), dtype=np.float32)
                plane[y - top : y - top + height, x - left : x - left + width] = contrast
                projected = (
                    plane.reshape(
                        (bottom - top) // step, step, (right - left) // step, step, 2
                    ).mean((1, 3))
                    if mode == "mean"
                    else plane[::step, ::step]
                )
                error = float(np.mean((projected - target) ** 2) ** 0.5)
                if error < best[0]:
                    best = (error, (width, height), (x, y))
        if best[1] is not None:
            result.append(
                {"character": char, "error": best[0], "size": best[1], "position": best[2]}
            )
    return sorted(result, key=lambda x: x["error"])[:limit]


def find_color_spans(image, *, box, threshold=25, min_pixels=4, gap=1):
    """Find contiguous colourful regions inside a known line or image box.

    Bounding boxes use exclusive right and bottom coordinates. The threshold is
    the channel spread in RGB units and `gap` merges adjacent x components.
    Colourful decorations and antialiased background can also be returned.
    """
    left, top, right, bottom = box
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("box must lie inside image")
    if threshold < 0 or min_pixels < 1 or gap < 0:
        raise ValueError("invalid threshold, min_pixels, or gap")
    rgb = np.asarray(image.convert("RGB").crop(box), dtype=np.int16)
    mask = (rgb.max(2) - rgb.min(2)) > threshold
    columns = np.flatnonzero(mask.any(0))
    if len(columns) == 0:
        return []
    cuts = np.flatnonzero(np.diff(columns) > gap + 1) + 1
    spans = []
    for group in np.split(columns, cuts):
        a, b = int(group[0]), int(group[-1]) + 1
        yy, xx = np.nonzero(mask[:, a:b])
        if len(xx) >= min_pixels:
            spans.append((left + a, top + int(yy.min()), left + b, top + int(yy.max()) + 1))
    return spans


def suggest_symbols(image, *, box, candidate, size, step, font, bg, mode, limit=20):
    """Match compact high-chroma spans close to a predicted letter origin.

    Use only on neutral bubbles. A span can also be a sticker or a decoration.
    Leave the original transcription untouched, returning separate alternatives.
    The size range assumes a single emoji of about one em.
    """
    spans = find_color_spans(image, box=box, threshold=125)
    starts = candidate["x"]
    results = []
    for left, top, right, bottom in spans:
        if max(right - left, bottom - top) > size * 1.6:
            continue
        center = (left + right) / 2
        slot = min(range(len(starts)), key=lambda n: abs(starts[n] + size / 2 - center))
        x0 = round(starts[slot])
        y0 = box[1]
        if abs(x0 + size / 2 - center) > size * 0.6:
            continue
        width = 2 * round(size * 1.06 / 2)
        stride = max(1, round(size * 0.08))
        sizes = [
            (w, round(w * 128 / 136)) for w in [width - stride, width, width + stride] if w >= 2
        ]
        positions = [(x0 + i * stride, y0 + j * stride) for i in range(-1, 3) for j in range(-1, 2)]

        def floor(x):
            return x // step * step

        def ceil(x):
            return (x + step - 1) // step * step

        # Avoid sampling adjoining non-mosaic UI controls.
        region = (
            max(0, floor(x0 - stride)),
            max(0, floor(y0 - stride)),
            min(floor(image.width), ceil(x0 + 2 * stride + sizes[-1][0])),
            min(floor(image.height), ceil(y0 + stride + sizes[-1][1])),
        )
        if region[2] <= region[0] or region[3] <= region[1]:
            continue
        matches = match_emoji(
            image,
            region=region,
            grid_step=step,
            font=font,
            sizes=sizes,
            positions=positions,
            bg=bg,
            limit=limit,
            mode=mode,
        )
        if matches:
            results.append(dict(position=slot, span=[left, top, right, bottom], matches=matches))
    return results
