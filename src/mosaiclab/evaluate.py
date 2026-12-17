"""Post-inference checks. These functions never generate visual hypotheses."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .report import render_report
from .workflow import load_evidence, read_json, write_json


def check_text(line, text):
    slots = line["slots"]
    if not isinstance(text, str):
        raise ValueError("候选须为字符串")
    if len(text) != len(slots):
        return {"text": text, "accepted": False, "reason": "length", "expected": len(slots)}
    misses = []
    values = []
    for j, (c, s) in enumerate(zip(text, slots, strict=True), 1):
        idx = s["chars"].find(c)
        if idx < 0:
            misses.append({"position": j, "char": c})
        values.append(s["errors"][idx] if idx >= 0 else None)
    return {"text": text, "accepted": not misses, "outside": misses, "errors": values}


def check_proposals(results, path: Path):
    index = {line["id"]: line for line in results["lines"]}
    packets = {}
    for no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        item = json.loads(raw)
        ident = item["id"]
        seq = item["candidates"]
        if ident not in index or ident in packets or not isinstance(seq, list):
            raise ValueError(f"第 {no} 行 id 未知、重复或 candidates 无效")
        if len(seq) > 3 or not all(isinstance(s, str) for s in seq) or len(seq) != len(set(seq)):
            raise ValueError(f"第 {no} 行需要 0 到 3 个不重复的候选")
        packets[ident] = [check_text(index[ident], s) for s in seq]
    return {"missing_ids": [i for i in index if i not in packets], "lines": packets}


def explain_exclusions(folder, results, proposals):
    """Annotate rejections with the actual measured error, without overriding the cutoff."""
    meta, arrays = load_evidence(folder)
    chars = {c: i for i, c in enumerate(meta["charset"])}
    for line, row, arr in zip(results["lines"], meta["lines"], arrays, strict=True):
        if row["id"] != line["id"] or results["job_sha256"] != meta["job_sha256"]:
            raise ValueError("结果和误差矩阵的任务不一致")
        for record in proposals["lines"].get(row["id"], []):
            for miss in record.get("outside", []):
                col = chars.get(miss["char"])
                if col is None:
                    miss["reason"] = "outside_charset"
                else:
                    error = float(arr[miss["position"] - 1, col])
                    if not math.isfinite(error):
                        miss["reason"] = "unsupported_or_unsampled"
                    elif error > line["limit"]:
                        miss.update(reason="above_limit", error=error, limit=line["limit"])
                    else:
                        raise ValueError("已导出的候选与误差表不一致")
    return proposals


def audit(folder, path):
    results = read_json(folder / "results.json")
    return explain_exclusions(folder, results, check_proposals(results, path))


def references(path, lines):
    truth = read_json(path)
    if not isinstance(truth, dict) or set(truth) != {line["id"] for line in lines}:
        raise ValueError("答案 JSON 对象中的 id 需与这次实验完全一致")
    if not all(isinstance(s, str) and s for s in truth.values()):
        raise ValueError("每个答案须为非空字符串")
    return truth


def metrics(results, truth, proposals=None):
    summary = dict(
        lines=len(results["lines"]),
        characters=0,
        correct_length=0,
        covered=0,
        empty=0,
        singleton=0,
        singleton_correct=0,
        reachable=0,
        top1=0,
        topk=0,
        top1_characters=0,
    )
    if proposals is not None:
        summary.update(model_offered=0, model_passed=0, model_top1=0, model_any=0)
    details = {}
    for line in results["lines"]:
        ident = line["id"]
        ref = truth[ident]
        slots = line["slots"]
        summary["characters"] += len(ref)
        counts = [len(s["chars"]) for s in slots]
        summary["empty"] += counts.count(0)
        summary["singleton"] += counts.count(1)
        checked = check_text(line, ref)
        if len(ref) == len(slots):
            summary["correct_length"] += 1
            summary["covered"] += len(ref) - len(checked["outside"])
            summary["singleton_correct"] += sum(s["chars"] == c for s, c in zip(slots, ref))
        summary["reachable"] += checked["accepted"]
        top = [x["text"] for x in line["top"]]
        summary["top1"] += top[:1] == [ref]
        summary["topk"] += ref in top
        if top and len(top[0]) == len(ref):
            summary["top1_characters"] += sum(c == d for c, d in zip(ref, top[0]))
        checked["rank"] = top.index(ref) + 1 if ref in top else None
        if proposals is not None:
            candidates = proposals["lines"].get(ident, [])
            valid = [a["text"] for a in candidates if a["accepted"]]
            summary["model_offered"] += bool(candidates)
            summary["model_passed"] += bool(valid)
            summary["model_top1"] += valid[:1] == [ref]
            summary["model_any"] += ref in valid
        details[ident] = checked
    return {"summary": summary, "lines": details}


def evaluate(folder, truth_path, out, proposals_path=None):
    from .workflow import fresh

    results = read_json(folder / "results.json")
    truth = references(truth_path, results["lines"])
    proposals = check_proposals(results, proposals_path) if proposals_path else None
    report = metrics(results, truth, proposals)
    explain_exclusions(
        folder, results, {"lines": {key: [detail] for key, detail in report["lines"].items()}}
    )
    if proposals is not None:
        explain_exclusions(folder, results, proposals)
    fresh(out)
    if proposals is not None:
        write_json(out / "checked.json", proposals)
    write_json(out / "metrics.json", report)
    (out / "comparison.html").write_text(render_report(results, truth), encoding="utf-8")
    return report["summary"]


def sweep(folder, truth_path, limits):
    """Measure candidate coverage vs size at alternate cutoffs without decoding."""
    meta, arrays = load_evidence(folder)
    truth = references(truth_path, meta["lines"])
    index = {c: i for i, c in enumerate(meta["charset"])}
    values = []
    for t in limits:
        if not math.isfinite(t) or t < 0:
            raise ValueError("上限须为有限非负数")
        sizes = []
        n = hits = passed = one = 0
        for row, a in zip(meta["lines"], arrays, strict=True):
            ref = truth[row["id"]]
            n += len(ref)
            counts = (a <= t).sum(axis=1)
            sizes.extend(counts.tolist())
            if a.shape[0] != len(ref):
                continue
            valid = [c in index and float(scores[index[c]]) <= t for c, scores in zip(ref, a)]
            hits += sum(valid)
            passed += all(valid)
            one += sum(bool(flag and m == 1) for flag, m in zip(valid, counts))
        values.append(
            dict(
                limit=t,
                characters=n,
                covered=hits,
                empty=sizes.count(0),
                singleton=sizes.count(1),
                singleton_correct=one,
                median_size=float(np.median(sizes)),
                lines=len(arrays),
                reachable=passed,
            )
        )
    return values
