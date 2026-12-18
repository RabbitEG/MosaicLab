#!/usr/bin/env python3
"""Run an annotated job locally. Preserve each prediction before the next step."""

import argparse
import math
import subprocess
import sys
from pathlib import Path

from mosaiclab import __version__
from mosaiclab.ballot import run_ballot
from mosaiclab.consensus import run_consensus
from mosaiclab.joint import run_joint
from mosaiclab.substitute import run_substitute
from mosaiclab.terms import point_terms, run_terms
from mosaiclab.workflow import digest, export, fresh, measure, model, rank, read_json, write_json


def options(argv=None):
    p = argparse.ArgumentParser(description="从行框配置到首选、逐字表和复核清单")
    p.add_argument("job", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fixed", action="store_true", help="使用固定字位，samples 模式自动开启")
    p.add_argument(
        "--proposal",
        type=Path,
        action="append",
        default=[],
        help="固定字位模型候选 JSON，可多次指定",
    )
    p.add_argument(
        "--vote", type=Path, action="append", default=[], help="混排独立预测 JSON，至少两份"
    )
    lm = p.add_mutually_exclusive_group()
    lm.add_argument("--corpus", type=Path)
    lm.add_argument("--legacy-lm", type=Path)
    p.add_argument("--k", type=int)
    p.add_argument("--wordlist", type=Path, help="用于固定字位或左上角取样的 point 行")
    p.add_argument("--causal", type=Path, help="本地整句重排模型目录")
    p.add_argument("--bert", type=Path, help="本地单字校对模型目录")
    p.add_argument("--context-check", action="store_true", help="粗格均值图增加上下文复核")
    p.add_argument("--refine-notices", action="store_true", help="进一步复核通知中的重复短语")
    p.add_argument("--model-python", type=Path, default=Path(sys.executable))
    p.add_argument("--latin-penalty", type=float, default=0.0)
    p.add_argument("--sensitivity", type=float, default=0.0)
    a = p.parse_args(argv)
    job = read_json(a.job)
    a.fixed = a.fixed or job["mode"] == "samples"
    if a.proposal and not a.fixed:
        p.error("--proposal 仅支持固定字位任务")
    if a.vote and (a.fixed or len(a.vote) < 2):
        p.error("--vote 需混排任务和至少两份独立预测")
    if a.context_check and (a.fixed or not a.bert or job["mode"] != "mean"):
        p.error("--context-check 需要 mean 联合排版任务与 --bert")
    if a.refine_notices and (
        a.fixed
        or not a.bert
        or job["mode"] != "point"
        or not isinstance(job.get("width_first"), dict)
        or not job["width_first"].get("schedule")
    ):
        p.error("--refine-notices 需要 point 日程任务与 --bert")
    if a.fixed and (a.bert or a.causal or a.sensitivity):
        p.error("固定字位使用 --wordlist，不能同时指定模型或墨量检查")
    if not a.fixed and a.wordlist and job["mode"] != "point":
        p.error("词表检索需要固定字位或 point 模式")
    if not 0 <= a.sensitivity < 1:
        p.error("sensitivity 应在 [0,1) 内")
    if a.latin_penalty and (
        not a.causal or a.latin_penalty < 0 or not math.isfinite(a.latin_penalty)
    ):
        p.error("latin-penalty 需要 --causal 和非负有限数值")
    for path in (a.causal, a.bert):
        if path and not path.is_dir():
            p.error(f"缺少本地模型目录 {path}")
    if a.k is None:
        a.k = 3 if a.fixed else 4 if job.get("width_first") is not None else 40
    if a.k < 1:
        p.error("k 必须为正")
    return a


def run_fixed(a, root):
    info, errors = measure(a.job)
    lm = model(info["charset"], a.corpus, a.legacy_lm)
    scores = rank(info, errors, k=a.k, lm=lm)
    if lm:
        scores["corpus_sha256"] = digest(a.corpus or a.legacy_lm)
    export(root, info, errors, scores)
    guesses = {r["id"]: r["top"][0]["text"] if r["top"] else "" for r in scores["lines"]}
    write_json(root / "prediction.json", guesses)
    if a.wordlist:
        run_terms(root, a.wordlist, a.out / "terms")
        return a.out / "terms"
    return root


def model_step(a, script, *args):
    path = Path(__file__).with_name(script)
    subprocess.run([str(a.model_python), str(path), *map(str, args)], check=True)


def run_layout(a, root):
    run_joint(a.job, root, k=a.k, legacy=a.legacy_lm, corpus=a.corpus)
    path = root / "joint.json"
    latest = root
    if a.causal:
        latest = a.out / "causal"
        model_step(
            a,
            "rerank_local.py",
            path,
            "--model",
            a.causal,
            "--out",
            latest,
            "--latin-penalty",
            a.latin_penalty,
        )
    table = a.out / "substitute"
    run_substitute(
        a.job, path, table, prediction=latest / "prediction.json", sensitivity=a.sensitivity
    )
    job = read_json(a.job)
    schedule = (job.get("width_first") or {}).get("schedule", False)
    if schedule == "auto":
        schedule = read_json(path)["width_first"]["schedule"]
    if schedule:
        from mosaiclab.date_consistency import check_dates

        check_dates(table, latest / "prediction.json", a.out / "dates")
        latest = a.out / "dates"
    if a.bert:
        thresholds = []
        if schedule:
            thresholds = ["--notices", "--scale", 1, "--margin", 1.5, "--visual-limit", 14]
        elif job["mode"] == "point":
            thresholds = ["--scale", 1, "--margin", 1.8, "--visual-limit", 14]
        model_step(
            a,
            "masked_local.py",
            table,
            "--model",
            a.bert,
            "--prediction",
            latest / "prediction.json",
            "--out",
            a.out / "masked",
            *thresholds,
        )
        latest = a.out / "masked"
    if a.context_check:
        model_step(
            a,
            "masked_local.py",
            table,
            "--model",
            a.bert,
            "--prediction",
            latest / "prediction.json",
            "--out",
            a.out / "context",
            "--context-check",
        )
        latest = a.out / "context"
    if a.refine_notices and schedule:
        model_step(
            a,
            "notice_local.py",
            table,
            "--model",
            a.bert,
            "--prediction",
            latest / "prediction.json",
            "--out",
            a.out / "refined",
        )
        latest = a.out / "refined"
    if a.wordlist:
        point_terms(table, latest / "prediction.json", a.wordlist, a.out / "terms")
        latest = a.out / "terms"
    return latest


def review_items(lines, prediction):
    """Flag visual ties or changed winners without consulting any reference text."""
    items = []
    for line in lines:
        for slot in line["slots"]:
            if slot.get("rank_changed") or slot.get("tied"):
                key, i = line["id"], slot["position"]
                items.append(
                    dict(
                        id=key,
                        position=i,
                        prediction=prediction[key][i - 1],
                        gain_winners=slot["gain_winners"],
                        tied=slot["tied"],
                        rank_changed=slot["rank_changed"],
                    )
                )
    return items


def main(argv=None):
    a = options(argv)
    fresh(a.out)
    root = a.out / ("fixed" if a.fixed else "joint")
    latest = run_fixed(a, root) if a.fixed else run_layout(a, root)
    if a.proposal:
        run_ballot(root, latest / "prediction.json", a.proposal, a.out / "ballot")
        latest = a.out / "ballot"
    if a.vote:
        run_consensus(a.out / "substitute", latest / "prediction.json", a.vote, a.out / "consensus")
        latest = a.out / "consensus"
    result = read_json(latest / "prediction.json")
    if a.sensitivity:
        table = read_json(a.out / "substitute/substitutions.json")
        write_json(a.out / "review.json", review_items(table["lines"], result))
    write_json(a.out / "prediction.json", result)
    stages = [
        {"name": stage, "sha256": digest(a.out / stage / "prediction.json")}
        for stage in (
            "fixed",
            "joint",
            "causal",
            "dates",
            "masked",
            "context",
            "refined",
            "terms",
            "ballot",
            "consensus",
        )
        if (a.out / stage / "prediction.json").is_file()
    ]
    write_json(
        a.out / "pipeline.json",
        dict(
            version=__version__,
            job_sha256=digest(a.job),
            stages=stages,
            final=latest.name,
            k=a.k,
            sensitivity=a.sensitivity,
            wordlist_sha256=digest(a.wordlist) if a.wordlist else None,
        ),
    )
    print(a.out / "prediction.json")


if __name__ == "__main__":
    main()
