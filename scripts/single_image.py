"""Run one Chinese screenshot with a standard alphabet and no topic or proposal input."""

import argparse
import string
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline  # noqa: E402
import point_mixture  # noqa: E402

from mosaiclab import __version__  # noqa: E402
from mosaiclab.clues import make_clues  # noqa: E402
from mosaiclab.workflow import (  # noqa: E402
    alphabet,
    digest,
    find_grid,
    fresh,
    parse_lines,
    read_json,
    resolve,
    write_json,
)

MIXED = (
    string.ascii_letters
    + string.digits
    + string.punctuation
    + "，。！？：；、（）【】「」『』《》〈〉“”‘’〔〕—–…·～％＋－＝￥＠＃＆／"
)


def prepare(source, *, has_corpus):
    """Keep image calibration, reset alphabets and choose one policy per measurement type."""
    original = read_json(source)
    mode = original["mode"]
    if mode not in {"mean", "point", "samples"}:
        raise ValueError("expected mean, point or samples")
    shared = {"size", "bg", "fg", "scale", "limit", "joint"}
    fields = shared | {"mode", "font_index", "grid"}
    job = {k: original[k] for k in sorted(fields) if k in original}
    for path in ["image", "font", "emoji_font"]:
        if original.get(path):
            job[path] = str(resolve(source.parent, original[path]))
    job["lines"] = [
        {k: row[k] for k in sorted(shared | {"id", "box", "count", "sampling"}) if k in row}
        for row in original["lines"]
    ]
    job["charset"] = alphabet({}, source.parent) + ("" if mode == "samples" else MIXED)
    for row in [job, *job["lines"]]:
        if "joint" in row:
            row["joint"].pop("frequency_weight", None)
    if mode == "samples":
        return job, "samples"
    if job.get("grid", "auto") == "auto":
        with Image.open(job["image"]) as image:
            grid = find_grid(image.convert("RGB"), parse_lines(job, image))
        if grid.get("confidence", 0) < 0.3:
            raise ValueError("自动网格不可靠，请先检查 grid")
        job["grid"] = grid
    if mode == "point":
        job["width_first"] = {
            "schedule": "auto",
            "latin": True,
            "latin_tail": 3.1,
            "symbols": (original.get("width_first") or {}).get("symbols", False),
            "half_end": (original.get("width_first") or {}).get("half_end", False),
        }
        if has_corpus:
            job.setdefault("joint", {})["frequency_weight"] = 0.35
        return job, "point"
    advance = job.get("joint", {}).get("advance", job["size"])
    return job, "coarse" if advance < 4 * job["grid"]["step"] else "fine"


def pipeline_args(args, route):
    flags = [
        args.out / "job.json",
        "--out",
        args.out / "reading",
        "--model-python",
        args.model_python,
    ]
    if args.corpus:
        flags.extend(["--corpus", args.corpus])
    if args.legacy_lm:
        flags.extend(["--legacy-lm", args.legacy_lm])
    if args.bert and route != "samples":
        flags.extend(["--bert", args.bert])
        if route == "point":
            flags.append("--refine-notices")
        if route == "coarse":
            flags.append("--context-check")
    if args.causal and route == "coarse":
        flags.extend(["--causal", args.causal, "--latin-penalty", 2])
    return list(map(str, flags))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("job", type=Path)
    p.add_argument("--out", type=Path, required=True)
    lm = p.add_mutually_exclusive_group()
    lm.add_argument("--corpus", type=Path)
    lm.add_argument("--legacy-lm", type=Path)
    p.add_argument("--bert", type=Path)
    p.add_argument("--causal", type=Path)
    p.add_argument("--model-python", type=Path, default=Path(sys.executable))
    a = p.parse_args(argv)
    job, route = prepare(a.job, has_corpus=bool(a.corpus or a.legacy_lm))
    flags = pipeline_args(a, route)
    fresh(a.out)
    prepared = a.out / "job.json"
    write_json(prepared, job)
    write_json(
        a.out / "recipe.json",
        dict(
            version=__version__,
            source_sha256=digest(a.job),
            job_sha256=digest(prepared),
            route=route,
            pipeline_args=flags,
            corpus_sha256=digest(a.corpus or a.legacy_lm) if a.corpus or a.legacy_lm else None,
        ),
    )
    pipeline.main(flags)
    root = a.out / "reading"
    run = root / ("fixed" if route == "samples" else "substitute")
    mixture = None
    if route == "samples":
        mixture = a.out / "mixture"
        point_mixture.main([str(prepared), str(run), str(mixture), "--adapt"])
    make_clues(run, a.out / "clues", mixture=mixture, corpus=a.corpus, legacy=a.legacy_lm)
    recipe = read_json(a.out / "recipe.json")
    recipe["clues_sha256"] = digest(a.out / "clues/clues.json")
    write_json(a.out / "recipe.json", recipe)


if __name__ == "__main__":
    main()
