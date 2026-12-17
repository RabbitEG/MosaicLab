"""Check ranked whole-line proposals against both slots and a rerendered point grid."""

import argparse
import math
from pathlib import Path

from .ballot import _measure
from .clues import load_substitutions
from .reflow import load_job, measure_alternatives
from .workflow import digest, fresh, read_json, write_json


def qualify(models, key, matrix, chars, limit):
    pool = {}
    for i, model in enumerate(models, 1):
        for j, s in enumerate(model.get(key, []), 1):
            pool.setdefault(s, []).append(dict(model=i, rank=j))
    records = []
    for text, sources in pool.items():
        misses = _measure(text, matrix, chars, limit)
        records.append(dict(text=text, sources=sources, eligible=not misses, misses=misses))
    return records


def select(original, records):
    passed = [v for v in records if v["eligible"]]
    if not passed:
        return original, "no_eligible_proposal"
    if len(passed) > 1:
        return original, "competing_proposals"
    candidate = passed[0]
    if candidate["text"] == original:
        return original, "unchanged"
    if not any(source["rank"] == 1 for source in candidate["sources"]):
        return original, "not_ranked_first"
    if candidate.get("measurement") is None:
        return original, "unscored_layout"
    if not all(math.isfinite(candidate[k]) and candidate[k] < 0 for k in ("delta", "ink_delta")):
        return original, "no_visual_gain"
    return candidate["text"], "accepted"


def review(job_path, joint_path, table, prediction, proposals, out):
    joint, pred, image, font = load_job(job_path, joint_path, prediction)
    data, matrices = load_substitutions(table)
    limit = data["limit"]
    if type(limit) not in (float, int) or not math.isfinite(limit) or limit < 0:
        raise ValueError("代价门槛无效")
    ids = [row["id"] for row in joint["lines"]]
    if (
        data.get("joint_sha256") != digest(joint_path)
        or data["charset"] != joint["charset"]
        or not data["charset"]
        or len(set(data["charset"])) != len(data["charset"])
        or ids != [row["id"] for row in data["lines"]]
    ):
        raise ValueError("替换表和排版不一致")
    if not proposals or any(
        p.samefile(other) for i, p in enumerate(proposals) for other in proposals[:i]
    ):
        raise ValueError("请提供不同的候选文件")
    sources = [read_json(p) for p in proposals]
    for model in sources:
        if (
            not isinstance(model, dict)
            or not set(model).intersection(ids)
            or any(
                not isinstance(v, list) or any(not isinstance(t, str) for t in v)
                for v in model.values()
            )
        ):
            raise ValueError("每份提案必须含本图行号且每行对应候选字符串数组")
    audit = []
    output = {}
    chars = {c: i for i, c in enumerate(data["charset"])}
    half = bool(joint["width_first"].get("half_end"))
    for row, record, matrix in zip(joint["lines"], data["lines"], matrices, strict=True):
        k = row["id"]
        text = pred[k]
        if len(matrix) != len(text) or not (matrix >= 0).all() or len(record["slots"]) != len(text):
            raise ValueError("替换表含无效数值或字数不同")
        if row["candidates"]:
            path = next(
                (
                    c
                    for c in row["candidates"]
                    if c["text"] == record.get("layout_text", record["text"])
                ),
                None,
            )
            if path is None:
                raise ValueError("替换表布局不在原始路径中")
            row = {**row, "candidates": [path]}
        records = qualify(sources, k, matrix, chars, limit)
        eligible = [v for v in records if v["eligible"]]
        base, measured = measure_alternatives(
            image, row, joint["grid"], font, joint["font_index"], text, eligible, half
        )
        for entry, score in zip(eligible, measured):
            entry.update(score)
        output[k], reason = select(text, records)
        audit.append(
            dict(
                id=k,
                original=text,
                selected=output[k],
                reason=reason,
                reference=base,
                eligible_count=len(eligible),
                proposals=records,
            )
        )
    fresh(out)
    write_json(out / "prediction.json", output)
    inputs = dict(
        job=digest(job_path),
        joint=digest(joint_path),
        prediction=digest(prediction),
        table=digest(table / "substitutions.json"),
        matrix=digest(table / "deltas.npz"),
        proposals=[digest(p) for p in proposals],
        extra_lines=[[k for k in model if k not in ids] for model in sources],
    )
    write_json(out / "audit.json", dict(inputs=inputs, limit=limit, lines=audit))
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("job_path", "joint_path", "table", "prediction"):
        p.add_argument(name, type=Path)
    p.add_argument("proposals", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    review(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    main()
