"""Create a standalone local page for annotating a mosaic image."""

from __future__ import annotations

import base64
import copy
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image


def render_editor(image: Image.Image, job: dict[str, Any]) -> str:
    """Embed the source image and a JSON configuration in a self-contained page.

    The page operates in image pixel coordinates and never transmits data.
    Existing keys in the configuration are preserved on export.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image")
    if not isinstance(job, dict):
        raise TypeError("job must be a dict")
    if image.width < 1 or image.height < 1:
        raise ValueError("image must not be empty")
    config = copy.deepcopy(job)
    config.setdefault("lines", [])
    if not isinstance(config["lines"], list):
        raise ValueError("lines must be a list")
    config.setdefault("grid", {"step": 10, "origin": [0, 0]})
    if not isinstance(config["grid"], dict):
        raise ValueError("grid must be an object")
    try:
        data = (
            json.dumps(config, ensure_ascii=False, allow_nan=False)
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
        )
    except (ValueError, TypeError) as exc:
        raise ValueError("job must contain JSON-compatible values") from exc
    stream = io.BytesIO()
    image.convert("RGB").save(stream, format="PNG")
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    template = Path(__file__).with_name("editor.html").read_text(encoding="utf-8")
    return template.replace("/*__MOSAIC_JOB__*/", data).replace("__MOSAIC_IMAGE__", encoded)
