"""Render a self-contained candidate report without sending data to a service."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def render_report(results: dict[str, Any], truth: dict[str, str] | None = None) -> str:
    """Return an offline HTML report.

    ``results`` holds a name, a sampling mode, grid metadata, the size of the
    candidate alphabet and a list of lines. Each line contains its id, box,
    threshold, all admitted candidates per position, optional image data URI,
    and search results. Error values are scores, not calibrated probabilities.
    An optional truth mapping is embedded only when supplied.
    """
    if not isinstance(results, dict):
        raise ValueError("results must be a mapping")
    if not isinstance(results.get("name"), str):
        raise ValueError("name must be a string")
    if results.get("mode") not in {"mean", "point", "samples"}:
        raise ValueError("unknown sampling mode")
    grid = results.get("grid")
    if (
        not isinstance(grid, dict)
        or not isinstance(grid.get("origin"), (list, tuple))
        or len(grid["origin"]) != 2
    ):
        raise ValueError("grid requires a step and two-element origin")
    for value in (grid.get("step"), *grid["origin"]):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("grid values must be finite numbers")
    if grid["step"] <= 0:
        raise ValueError("grid step must be positive")
    if (
        isinstance(results.get("charset_size"), bool)
        or not isinstance(results.get("charset_size"), int)
        or results["charset_size"] < 0
    ):
        raise ValueError("charset_size must be a nonnegative integer")
    lines = results.get("lines")
    if not isinstance(lines, list):
        raise ValueError("lines must be a list")
    seen: set[str] = set()
    for line in lines:
        if not isinstance(line, dict) or not isinstance(line.get("id"), str) or line["id"] in seen:
            raise ValueError("line ids must be unique strings")
        seen.add(line["id"])
        if not isinstance(line.get("box"), (list, tuple)) or len(line["box"]) != 4:
            raise ValueError("line box must contain four coordinates")
        if not isinstance(line.get("slots"), list):
            raise ValueError("line slots must be a list")
        limit = line.get("limit")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not math.isfinite(limit)
            or limit < 0
        ):
            raise ValueError("limit must be a finite nonnegative number")
        for slot in line["slots"]:
            if (
                not isinstance(slot, dict)
                or not isinstance(slot.get("chars"), str)
                or not isinstance(slot.get("errors"), list)
                or len(slot["chars"]) != len(slot["errors"])
            ):
                raise ValueError("candidate characters and errors must have equal lengths")
            if len(set(slot["chars"])) != len(slot["chars"]):
                raise ValueError("candidate characters must be unique")
            if any(
                isinstance(x, bool)
                or not isinstance(x, (int, float))
                or not math.isfinite(x)
                or x < 0
                or x > limit
                for x in slot["errors"]
            ):
                raise ValueError(
                    "candidate errors must be finite, nonnegative and within the limit"
                )
            if any(a > b for a, b in zip(slot["errors"], slot["errors"][1:])):
                raise ValueError("candidate errors must be sorted")
        if not isinstance(line.get("top", []), list):
            raise ValueError("top must be a list")
        for item in line.get("top", []):
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError("top entries must have text")
            score = item.get("score")
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
            ):
                raise ValueError("top scores must be finite numbers")
        preview = line.get("preview")
        if preview is not None and (
            not isinstance(preview, str) or not preview.startswith("data:image/png;base64,")
        ):
            raise ValueError("preview must be an embedded PNG data URI")
    if truth is not None:
        if not isinstance(truth, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in truth.items()
        ):
            raise ValueError("truth must map line ids to strings")
    payload: dict[str, Any] = {"results": results}
    if truth is not None:
        payload["truth"] = truth
    # Avoid an attacker-controlled closing script tag while preserving the JSON
    # value, including astral Unicode and line separators.
    encoded = (
        json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    return template.replace("/*__REPORT_DATA__*/", "const payload=" + encoded + ";", 1)
