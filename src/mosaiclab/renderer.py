"""Render a collection of glyphs on equally sized, baseline-aligned canvases.

The returned coordinates are integer pixels. Advances remain fractional to
support proportional fonts and accumulated subpixel layout measurements.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class GlyphAtlas:
    ink: np.ndarray
    advances: np.ndarray
    origin: tuple[int, int]
    supported: np.ndarray


def render_glyphs(font, size, chars, index=0, padding=2, *, hint=None, phase=0.0):
    """Build ink masks with a shared origin and no clipped glyph bearings.

    `origin` is (x, y), where x is the pen position and y is the baseline.
    `ink` is float32 in [0, 1], shaped (len(chars), height, width).
    The lookup is positional and preserves duplicate characters.
    Unsupported code points are marked false and have empty ink masks.
    Padding is measured in pixels on all sides. Integer sizes use Pillow by
    default. Set hint to none, normal, or light to use the optional FreeType
    backend, which also supports fractional sizes and a subpixel x phase.
    """
    if hint is not None or phase or not isinstance(size, int):
        return render_freetype(font, size, chars, index, padding, hint or "none", phase)
    if not isinstance(size, int) or not 1 <= size <= 512:
        raise ValueError("size must be an integer from 1 to 512")
    if not isinstance(padding, int) or not 0 <= padding <= 512:
        raise ValueError("padding must be an integer from 0 to 512")
    if not isinstance(chars, str) or not chars:
        raise ValueError("chars must be a nonempty string")
    path = Path(font).expanduser().resolve(strict=True)
    face = ImageFont.truetype(str(path), size, index=index)

    def key(ch):
        mask = face.getmask(ch)
        return mask.size, bytes(mask)

    missing = key(chr(0x10FFFF))
    supported = np.asarray([key(ch) != missing for ch in chars], dtype=bool)
    advances = np.asarray([face.getlength(ch) for ch in chars], dtype=np.float32)
    bboxes = [face.getbbox(ch, anchor="ls") for ch, ok in zip(chars, supported) if ok]
    x0 = min([0] + [b[0] for b in bboxes])
    y0 = min([0] + [b[1] for b in bboxes])
    x1 = max([1] + [b[2] for b in bboxes])
    y1 = max([1] + [b[3] for b in bboxes])
    origin = (padding - x0, padding - y0)
    dimensions = (x1 - x0 + padding * 2, y1 - y0 + padding * 2)
    ink = np.zeros((len(chars), dimensions[1], dimensions[0]), dtype=np.float32)
    image = Image.new("L", dimensions)
    draw = ImageDraw.Draw(image)
    for i, (ch, ok) in enumerate(zip(chars, supported)):
        if ok:
            draw.rectangle((0, 0, dimensions[0], dimensions[1]), fill=0)
            draw.text(origin, ch, font=face, anchor="ls", fill=255)
            ink[i] = np.asarray(image, dtype=np.float32) / 255.0
    return GlyphAtlas(ink=ink, advances=advances, origin=origin, supported=supported)


def render_freetype(font, size, chars, index=0, padding=2, hint="none", phase=0.0):
    """Render fractional-size glyphs with freetype-py and explicit hinting.

    `phase` is the subpixel x offset relative to the integer pen origin, in
    pixels. An atlas with a phase must be positioned at the integer component
    of the requested pen coordinate. Requires the optional points dependency.
    """
    if not isinstance(size, (int, float)) or not 1 <= size <= 512:
        raise ValueError("size must be between 1 and 512")
    if not isinstance(padding, int) or not 0 <= padding <= 512:
        raise ValueError("padding must be an integer from 0 to 512")
    if not isinstance(chars, str) or not chars:
        raise ValueError("chars must be a nonempty string")
    if hint not in ("none", "normal", "light"):
        raise ValueError("hint must be none, normal or light")
    if not 0 <= phase < 1:
        raise ValueError("phase must be in [0, 1)")
    try:
        import freetype
    except ImportError as exc:
        raise ImportError("install mosaiclab[points] to use the FreeType renderer") from exc
    path = Path(font).expanduser().resolve(strict=True)
    face = freetype.Face(str(path), index=index)
    face.set_char_size(round(size * 64))
    face.set_transform(
        freetype.Matrix(0x10000, 0, 0, 0x10000), freetype.Vector(round(phase * 64), 0)
    )
    flags = freetype.FT_LOAD_RENDER
    if hint == "none":
        flags |= freetype.FT_LOAD_NO_HINTING
    elif hint == "light":
        flags |= freetype.FT_LOAD_TARGET_LIGHT
    rows, advances, supported = [], [], []
    for ch in chars:
        present = face.get_char_index(ord(ch)) != 0
        supported.append(present)
        if not present:
            rows.append((0, 0, np.zeros((0, 0), dtype=np.float32)))
            advances.append(0.0)
            continue
        face.load_char(ch, flags)
        bitmap = face.glyph.bitmap
        if bitmap.width and bitmap.rows:
            a = np.asarray(bitmap.buffer, dtype=np.float32).reshape(bitmap.rows, bitmap.pitch)
            a = a[:, : bitmap.width] / 255.0
        else:
            a = np.zeros((0, 0), dtype=np.float32)
        rows.append((face.glyph.bitmap_left, -face.glyph.bitmap_top, a))
        advances.append(face.glyph.advance.x / 64.0)
    x0 = min([0] + [x for x, y, a in rows if a.size])
    y0 = min([0] + [y for x, y, a in rows if a.size])
    x1 = max([1] + [x + a.shape[1] for x, y, a in rows if a.size])
    y1 = max([1] + [y + a.shape[0] for x, y, a in rows if a.size])
    ox, oy = padding - x0, padding - y0
    ink = np.zeros((len(chars), y1 - y0 + 2 * padding, x1 - x0 + 2 * padding), dtype=np.float32)
    for i, (x, y, a) in enumerate(rows):
        if a.size:
            ink[i, oy + y : oy + y + a.shape[0], ox + x : ox + x + a.shape[1]] = a
    return GlyphAtlas(
        ink, np.asarray(advances, dtype=np.float32), (ox, oy), np.asarray(supported, dtype=bool)
    )
