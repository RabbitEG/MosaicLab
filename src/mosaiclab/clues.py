"""Build per-position and multi-character clues without access to transcripts."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .search import BigramLM
from .workflow import digest, fresh, load_evidence, read_json, write_json


def relative(matrix):
    """Subtract the best finite cost without inventing evidence in empty rows."""
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or not a.shape[1] or np.isnan(a).any() or (a < 0).any():
        raise ValueError("代价必须是非负矩阵，未支持的字符用正无穷")
    lo = a.min(axis=1, keepdims=True)
    return a - np.where(np.isfinite(lo), lo, 0)


def combine(errors, scale, mixture=None, edges=None):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale 需要正有限数值")
    raw = relative(errors)
    if mixture is None and edges is None:
        return 0.5 * (raw / scale) ** 2
    # Extra models are conditional on the same observation, not independent.
    # They change the order only. Hard exclusions use raw measurement errors.
    prior = 0.3 * np.minimum(6.0, 0.5 * (raw / 65.0) ** 2)
    for matrix, weight in [(mixture, 1.1), (edges, 0.22)]:
        if matrix is not None:
            penalty = relative(matrix)
            if penalty.shape != raw.shape:
                raise ValueError("辅助分数矩阵维度不同")
            prior += weight * np.where(np.isfinite(penalty), penalty, 12.0)
    prior[~np.isfinite(raw)] = np.inf
    return prior


def extra_scores(folder, key, run, meta):
    provenance = read_json(folder / "provenance.json")
    for name, path in [("evidence_sha256", "evidence.json"), ("errors_sha256", "errors.npz")]:
        if provenance.get(name) != digest(run / path):
            raise ValueError("额外测量和原有证据文件不匹配")
    ids = [row["id"] for row in meta["lines"]]
    path = folder / f"{key}.npz"
    with np.load(path, allow_pickle=False) as data:
        if data["charset"].item() != meta["charset"] or data["line_ids"].tolist() != ids:
            raise ValueError("额外测量字表或行号不一致")
        values = [data[str(i)] for i in range(len(ids))]
    return values, digest(path)


def vocabulary(paths, index, max_len):
    """Read one word per line or tab-separated Rime entries. No YAML execution."""
    counts = Counter()
    for path in paths:
        with path.open(encoding="utf-8-sig") as file:
            for line in file:
                parts = line.strip().split("\t")
                word = parts[0]
                if (
                    not 2 <= len(word) <= max_len
                    or word.startswith("#")
                    or not all(c in index for c in word)
                ):
                    continue
                count = (
                    int(parts[-1])
                    if len(parts) > 1 and parts[-1].isascii() and parts[-1].isdigit()
                    else 1
                )
                counts[word] += max(1, count)
    result = {}
    for word, weight in counts.items():
        result.setdefault(len(word), []).append((word, weight))
    return result


def topic_counts(paths, max_len):
    counts = Counter()
    for path in paths:
        with path.open(encoding="utf-8-sig") as file:
            for text in file:
                text = text.strip()
                for n in range(1, min(max_len, len(text)) + 1):
                    counts.update(text[i : i + n] for i in range(len(text) + 1 - n))
    return counts


def log_freq(chars, topic, corpus=None, legacy=None):
    if corpus and legacy:
        raise ValueError("通用语料和兼容词频只能选一个")
    if legacy:
        lm = BigramLM.from_legacy(chars, legacy)
        freq = lm.unigram()
    elif corpus:
        base = topic_counts([corpus], 1)
        freq = np.array([base[c] + 1 for c in chars], float)
        freq /= freq.sum()
    else:
        freq = np.full(len(chars), 1.0 / len(chars))
    if topic:
        local = np.array([topic[c] + 0.01 for c in chars], float)
        freq = freq + 0.6 * local / local.sum()
    return np.log(freq)


def term_blocks(groups, index, topic, block_size=32768):
    for n, group in sorted(groups.items()):
        for start in range(0, len(group), block_size):
            chunk = group[start : start + block_size]
            words = [k for k, v in chunk]
            ids = np.asarray([[index[c] for c in w] for w in words], dtype=np.int32)
            weight = 0.5 * np.log1p([v for k, v in chunk]) + np.log1p(
                [100.0 * topic[w] for w in words]
            )
            yield n, words, ids, weight


def span_clues(lines, blocks, keep):
    """Search the full dictionary, retaining top-k per starting position and length."""
    best = [{} for _ in lines]
    for n, words, ids, weight in blocks:
        for line, state in zip(lines, best, strict=True):
            visual, eligible = line
            for pos in range(len(visual) - n + 1):
                rows = np.arange(pos, pos + n)
                ok = np.flatnonzero(eligible[rows, ids].all(axis=1))
                if not len(ok):
                    continue
                values = weight[ok] - visual[rows, ids[ok]].sum(axis=1)
                winners = np.argsort(-values, kind="stable")[:keep]
                key = (pos, n)
                count, items = state.get(key, (0, []))
                items.extend((words[ok[t]], float(values[t])) for t in winners)
                state[key] = (count + len(ok), sorted(items, key=lambda item: -item[1])[:keep])
    return [
        [
            dict(
                position=i + 1,
                length=n,
                count=count,
                truncated=count > len(items),
                words=[w for w, v in items],
                scores=[round(v, 5) for w, v in items],
            )
            for (i, n), (count, items) in sorted(state.items())
        ]
        for state in best
    ]


def load_substitutions(run):
    """Read width-conditioned alternatives. Keep failed layouts as empty lines."""
    meta = read_json(run / "substitutions.json")
    if "deltas_sha256" in meta and meta["deltas_sha256"] != digest(run / "deltas.npz"):
        raise ValueError("替换表与误差矩阵的哈希不一致")
    matrices = []
    chars = meta["charset"]
    with np.load(run / "deltas.npz", allow_pickle=False) as archive:
        used = set()
        for row in meta["lines"]:
            key = row.get("array")
            if key is None:
                matrix = np.empty((0, len(chars)))
            elif key in used or key not in archive:
                raise ValueError("重复或缺失的混排矩阵")
            else:
                used.add(key)
                matrix = archive[key]
            if matrix.shape != (len(row["text"]), len(chars)):
                raise ValueError("混排矩阵与行长或字表不同")
            matrices.append(matrix)
    return meta, matrices


def make_clues(
    run,
    out,
    *,
    dictionaries=(),
    topic=(),
    corpus=None,
    legacy=None,
    mixture=None,
    edges=None,
    shortlist=90,
    phrases=12,
    max_len=4,
    ordered_charset=False,
    prediction=None,
):
    if min(shortlist, phrases) < 1 or max_len < 2:
        raise ValueError("短表与词组数量需为正，最大词长至少为 2")
    joint = (run / "substitutions.json").is_file()
    if joint:
        if (run / "evidence.json").exists():
            raise ValueError("两种输入不可放在同一目录")
        meta, matrices = load_substitutions(run)
        results = meta
        sources = ("substitutions.json", "deltas.npz")
    else:
        meta, matrices = load_evidence(run)
        results = read_json(run / "results.json")
        if not meta["job_sha256"] or results["job_sha256"] != meta["job_sha256"]:
            raise ValueError("字表或任务不一致")
        sources = ("results.json", "errors.npz", "evidence.json")
    chars = meta["charset"]
    if not chars or len(set(chars)) != len(chars):
        raise ValueError("字表或任务不一致")
    if (mixture or edges) and (joint or meta["mode"] != "samples"):
        raise ValueError("额外的单点测量仅可用于 samples 模式")
    counts = topic_counts(topic, max_len)
    indexes = {c: i for i, c in enumerate(chars)}
    prior = log_freq(chars, counts, corpus, legacy)
    if ordered_charset:
        if corpus or legacy or topic or not joint:
            raise ValueError("按字表顺序估计频率只适用于未指定语料的混排任务")
        prior = -0.87 * np.log(np.arange(len(chars), dtype=float) + 4.0)
    inputs = {s: digest(run / s) for s in sources}
    guesses = None
    if prediction:
        inputs["prediction"] = digest(prediction)
        guesses = read_json(prediction)
        if not isinstance(guesses, dict) or set(guesses) != {r["id"] for r in meta["lines"]}:
            raise ValueError("首选行号不匹配")
    inputs["dictionary"] = [digest(f) for f in dictionaries]
    inputs["topic"] = [digest(f) for f in topic]
    for name, path in [("corpus", corpus), ("legacy", legacy)]:
        if path:
            inputs[name] = digest(path)
    extra = {}
    for name, folder in [("mixture", mixture), ("edges", edges)]:
        if folder:
            extra[name], inputs[name] = extra_scores(folder, name, run, meta)
    lines = []
    tables = []
    packed = {}
    seen = set()
    for i, (row, res, matrix) in enumerate(
        zip(meta["lines"], results["lines"], matrices, strict=True)
    ):
        key = row["id"]
        if key in seen or key != res["id"] or len(matrix) != len(res["slots"]):
            raise ValueError("行号重复、错序或字数不一致")
        seen.add(key)
        limit = meta["limit"] if joint else res["limit"]
        if isinstance(limit, bool) or not math.isfinite(limit) or limit < 0:
            raise ValueError("原始门槛无效")
        if joint:
            visual = relative(matrix)
        else:
            visual = combine(matrix, res["scale"], **{kind: arr[i] for kind, arr in extra.items()})
        eligible = matrix <= limit
        tables.append((visual, eligible))
        packed[str(i)] = visual
        ranked = 0.86 * visual - prior if ordered_charset else visual - 0.9 * prior
        slots = []
        for j, mask in enumerate(eligible):
            ids = np.flatnonzero(mask)
            order = ids[np.argsort(ranked[j, ids], kind="stable")]
            letters = "".join(chars[t] for t in order)
            slots.append(
                dict(
                    position=j + 1,
                    count=len(letters),
                    chars=letters,
                    errors=matrix[j, order].tolist(),
                    shortlist=letters[:shortlist],
                )
            )
        item = dict(id=key, limit=limit, slots=slots)
        if guesses is not None:
            guess = guesses[key]
            if not isinstance(guess, str) or (guess and len(guess) != len(slots)):
                raise ValueError("首选字数不匹配")
            item["prediction"] = guess
        lines.append(item)
    groups = vocabulary(dictionaries, indexes, max_len)
    spans = span_clues(tables, term_blocks(groups, indexes, counts), phrases)
    summary = []
    for line, phr in zip(lines, spans, strict=True):
        line["spans"] = phr
        summary.append(f"行 {line['id']}，共 {len(line['slots'])} 个位置")
        if line.get("prediction"):
            summary.append("程序首选 " + line["prediction"])
        for s in line["slots"]:
            summary.append(f"{s['position']}（共 {s['count']} 个） {s['shortlist'] or '∅'}")
        for s in phr:
            summary.append(
                f"从第 {s['position']} 位起，{s['length']} 字词（共 {s['count']} 个） "
                + " ".join(s["words"])
            )
        summary.append("")
    fresh(out)
    np.savez_compressed(
        out / "scores.npz",
        **packed,
        charset=np.asarray(chars),
        log_freq=prior,
        line_ids=np.asarray([line["id"] for line in lines]),
    )
    write_json(
        out / "clues.json",
        dict(
            inputs=inputs,
            scores_sha256=digest(out / "scores.npz"),
            lines=lines,
            shortlist=shortlist,
            phrases=phrases,
            max_len=max_len,
            ordered_charset=ordered_charset,
            mode="substitute" if joint else meta["mode"],
        ),
    )
    (out / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dictionary", action="append", dest="dictionaries", type=Path, default=[])
    p.add_argument("--topic", action="append", type=Path, default=[])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--corpus", type=Path)
    g.add_argument("--legacy-lm", dest="legacy", type=Path)
    p.add_argument("--mixture", type=Path)
    p.add_argument("--edges", type=Path)
    p.add_argument("--shortlist", type=int, default=90)
    p.add_argument("--phrases", type=int, default=12)
    p.add_argument("--max-len", type=int, default=4)
    p.add_argument(
        "--ordered-charset", action="store_true", help="混排字表按频率从高到低排列时才可使用"
    )
    p.add_argument("--prediction", type=Path, help="附上同一批行的首选文本，仅供复核")
    make_clues(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    main()
