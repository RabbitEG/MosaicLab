"""Copy FreeType grayscale bitmaps into owned NumPy arrays."""

import ctypes

import numpy as np


def bitmap_pixels(bitmap):
    """Return top-to-bottom uint8 pixels, retaining an owned buffer after glyph reloads."""
    rows, width, pitch = bitmap.rows, bitmap.width, bitmap.pitch
    stride = abs(pitch)
    if not rows or not width:
        return np.empty((0, 0), dtype=np.uint8)
    if rows < 0 or width < 0 or stride < width:
        raise ValueError("invalid grayscale bitmap dimensions")

    # freetype-py's public buffer property constructs a Python integer per byte.
    # Only use its underlying pointer for its known ctypes Bitmap representation;
    # string_at immediately copies, so the result never borrows glyph memory.
    try:
        import freetype
    except ImportError:
        freetype = None

    bitmap_type = getattr(freetype, "Bitmap", ())
    struct_type = getattr(freetype, "FT_Bitmap", ())
    raw = getattr(bitmap, "_FT_Bitmap", None)
    if isinstance(bitmap, bitmap_type) and isinstance(raw, struct_type):
        pointer = raw.buffer
        if not pointer:
            raise ValueError("null bitmap buffer")
        address = ctypes.cast(pointer, ctypes.c_void_p).value
        if pitch < 0:
            address += pitch * (rows - 1)
        data = ctypes.string_at(address, rows * stride)
    else:
        data = bytes(bitmap.buffer)
        if len(data) != rows * stride:
            raise ValueError("invalid bitmap buffer length")
    pixels = np.frombuffer(data, dtype=np.uint8).reshape(rows, stride)
    if pitch < 0:
        pixels = pixels[::-1]
    return pixels[:, :width]
