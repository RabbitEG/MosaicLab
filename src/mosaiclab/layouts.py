"""Measure substitutions on each complete joint-decoder layout path."""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from .joint import FontBank, layout_for
from .substitute import replacements
from .workflow import alphabet, digest, fresh, parse_lines, read_json, resolve, write_json


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_path(path, row, chars, layout):
    if not isinstance(path, dict):
        raise ValueError("candidate must be an object")
    text, xs = path.get("text"), path.get("x")
    spaced, offset, cost = path.get("spaced"), path.get("offset"), path.get("cost")
    if (
        not isinstance(text, str)
        or len(text) != row["count"]
        or any(c not in chars for c in text)
        or not isinstance(xs, list)
        or len(xs) != len(text)
        or any(not _finite(x) for x in xs)
        or any(a > b for a, b in zip(xs, xs[1:]))
        or any(x < row["box"][0] - layout.size or x > row["box"][2] + layout.size for x in xs)
        or not _finite(offset)
        or abs(offset) > layout.size
        or not _finite(cost)
        or not isinstance(spaced, list)
        or any(type(i) is not int or not 0 <= i < len(text) for i in spaced)
        or len(set(spaced)) != len(spaced)
        or any(not layout.gap or not text[i].isascii() or not text[i].isalnum() for i in spaced)
    ):
        raise ValueError(f"invalid candidate for {row['id']}")
    return {key: path[key] for key in ("text", "x", "cost", "spaced", "offset")}


def _prepare(job_path, joint_path, k):
    job, joint = read_json(job_path), read_json(joint_path)
    image_path = resolve(job_path.parent, job["image"])
    font_path = resolve(job_path.parent, job["font"])
    for path, key in ((image_path, "input"), (font_path, "font"), (job_path, "job")):
        if digest(path) != joint[key + "_sha256"]:
            raise ValueError(f"{key} hash does not match joint measurement")
    chars = joint["charset"]
    if chars != alphabet(job, job_path.parent) or joint["font_index"] != job.get("font_index", 0):
        raise ValueError("charset or font index does not match job")
    grid = joint["grid"]
    if (
        joint["mode"] not in ("mean", "point")
        or joint["mode"] != job["mode"]
        or type(grid.get("step")) is not int
        or grid["step"] < 1
        or not isinstance(grid.get("origin"), (list, tuple))
        or len(grid["origin"]) != 2
        or any(type(x) is not int for x in grid["origin"])
    ):
        raise ValueError("invalid grid or mode")
    configured_grid = job.get("grid", "auto")
    if configured_grid != "auto" and any(
        configured_grid[key] != grid[key] for key in ("step", "origin")
    ):
        raise ValueError("grid does not match job")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    rows = parse_lines(job, image)
    joint_rows = joint["lines"]
    if not isinstance(joint_rows, list) or len(rows) != len(joint_rows):
        raise ValueError("line count does not match job")
    lines = []
    for row, result in zip(rows, joint_rows, strict=True):
        layout = layout_for(job, row)
        expected_layout = asdict(layout)
        expected_layout["offsets"] = list(expected_layout["offsets"])
        if (
            result["id"] != row["id"]
            or result["box"] != row["box"]
            or result["count"] != row["count"]
            or result["layout"] != expected_layout
            or result["bg"] != row.get("bg", job.get("bg", 255))
            or result["fg"] != row.get("fg", job.get("fg", 0))
            or not isinstance(result["candidates"], list)
        ):
            raise ValueError(f"geometry does not match job for {row['id']}")
        candidates = [_validate_path(p, row, chars, layout) for p in result["candidates"][:k]]
        lines.append(dict(id=row["id"], count=row["count"], candidates=candidates))
    return job, joint, image_path, font_path, image, rows, lines


def measure(job_path, joint_path, out, *, k=4, tolerance=0.5):
    """Measure up to k complete candidates per line and write a verified bundle."""
    job_path, joint_path, out = map(Path, (job_path, joint_path, out))
    if type(k) is not int or k < 1 or not _finite(tolerance) or tolerance < 0:
        raise ValueError("k must be positive and tolerance must be finite and nonnegative")
    job, joint, image_path, font_path, image, rows, lines = _prepare(job_path, joint_path, k)
    chars, grid = joint["charset"], joint["grid"]
    matrices = []
    bank = FontBank(font_path, joint["font_index"], chars)
    for row, result, line in zip(rows, joint["lines"], lines, strict=True):
        layout, candidates = layout_for(job, row), line["candidates"]
        scores = [
            replacements(
                image,
                row["box"],
                grid,
                joint["mode"],
                result["bg"],
                result["fg"],
                bank,
                layout,
                path,
                tolerance=tolerance,
            )
            for path in candidates
        ]
        matrix = np.stack(scores) if scores else np.empty((0, row["count"], len(chars)))
        if matrix.shape != (len(candidates), row["count"], len(chars)):
            raise ValueError("replacement matrix has an invalid shape")
        matrices.append(matrix)
    inputs = {
        key: {"path": str(path.resolve()), "sha256": digest(path)}
        for key, path in (
            ("job", job_path),
            ("joint", joint_path),
            ("image", image_path),
            ("font", font_path),
        )
    }
    fresh(out)
    np.savez_compressed(out / "scores.npz", **{str(i): a for i, a in enumerate(matrices)})
    meta = dict(
        charset=chars,
        lines=lines,
        k=k,
        tolerance=tolerance,
        inputs=inputs,
        scores_sha256=digest(out / "scores.npz"),
    )
    write_json(out / "layouts.json", meta)
    return meta, matrices


def load(folder):
    """Load the bundle, verifying source and archive hashes and array dimensions."""
    folder = Path(folder)
    meta = read_json(folder / "layouts.json")
    for name in ("job", "joint", "image", "font"):
        item = meta["inputs"][name]
        if digest(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"{name} hash mismatch")
    k, tolerance = meta["k"], meta["tolerance"]
    if type(k) is not int or k < 1 or not _finite(tolerance) or tolerance < 0:
        raise ValueError("invalid measurement options")
    paths = {name: Path(meta["inputs"][name]["path"]) for name in ("job", "joint", "image", "font")}
    _, joint, image_path, font_path, _, _, lines = _prepare(paths["job"], paths["joint"], k)
    if (
        image_path != paths["image"].resolve()
        or font_path != paths["font"].resolve()
        or meta["charset"] != joint["charset"]
        or meta["lines"] != lines
    ):
        raise ValueError("metadata does not match source layout paths")
    archive_path = folder / "scores.npz"
    if digest(archive_path) != meta["scores_sha256"]:
        raise ValueError("scores hash mismatch")
    with np.load(archive_path, allow_pickle=False) as archive:
        keys = [str(i) for i in range(len(meta["lines"]))]
        if set(archive.files) != set(keys):
            raise ValueError("score arrays do not match lines")
        matrices = [archive[key] for key in keys]
    for row, matrix in zip(meta["lines"], matrices, strict=True):
        if (
            matrix.shape != (len(row["candidates"]), row["count"], len(meta["charset"]))
            or matrix.dtype.kind != "f"
            or np.isnan(matrix).any()
            or np.isneginf(matrix).any()
        ):
            raise ValueError("invalid score matrix")
    return meta, matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_json", type=Path)
    parser.add_argument("joint_json", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=0.5)
    args = parser.parse_args()
    measure(args.job_json, args.joint_json, args.out, k=args.k, tolerance=args.tolerance)


if __name__ == "__main__":
    main()
