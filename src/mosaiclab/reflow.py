"""Review changed advances by placing all glyphs on the original point grid."""

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .initials import propose_initials, read_initials
from .joint import FontBank, Layout, _observations, _Projection
from .workflow import digest, fresh, read_json, resolve, write_json


def score_layout(projection, box, x0, text, path, half_end):
    """Compare all hypotheses on the same observed grid, including blank columns."""
    cfg = projection.cfg
    pen = box[0] + path["offset"] - x0
    lookup = {(ch, j >= len(projection.bank.chars)): j for j, ch in enumerate(projection.text)}
    spaced = set(path["spaced"])
    output = np.zeros_like(projection.obs)
    xs = []
    for j, c in enumerate(text):
        glyph = lookup.get((c, j in spaced))
        if glyph is None or not projection.valid[glyph]:
            return None
        tick = math.floor(pen * cfg.phases + 0.5)
        col, phase = divmod(tick, projection.period)
        start = projection.pad + col
        if start < 0 or start + projection.cols > len(output):
            return None
        output[start : start + projection.cols] += projection.project(phase)[glyph]
        xs.append(tick / cfg.phases + x0 + (cfg.gap if j in spaced else 0))
        pen += float(projection.widths[glyph])
    delta = output - projection.obs
    for edge in projection.edges:
        section = delta[projection.pad + edge]
        section -= projection.shrink * section.mean()
    observed = delta[projection.pad : -2 * projection.pad]
    loss = float(np.sum(observed**2, dtype=np.float64) / (2 * cfg.sigma**2))
    drift = pen + x0 + 1 - box[2]
    sigma = max(0.5, cfg.width_sigma * cfg.size)
    penalty = (drift / sigma) ** 2
    clipped = False
    if half_end and text[-1] in "，。、：！？；）】":
        # Some annotation boxes end after the ink-bearing half of a punctuation cell.
        short = 2 + ((drift - cfg.advance / 2) / sigma) ** 2
        if short < penalty:
            penalty, clipped = short, True
    return dict(visual=loss, width=penalty, score=loss + penalty, x=xs, half_end=clipped)


def ending_prefix(text):
    """An isolated half-width symbol within a final parenthesis can signal bad wrapping."""
    if not text.endswith("）") or "（" not in text:
        return None
    inner = text.rsplit("（", 1)[1][:-1]
    if "）" in inner or len(inner) < 3:
        return None
    if not re.fullmatch("[一-鿿]+[A-Za-z0-9][一-鿿]", inner):
        return None
    return text[-4]


def read_endings(paths, prefixes):
    """Read the last character of relevant two-character entries only."""
    results = defaultdict(dict)
    if prefixes:
        for path in paths:
            with path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    word = line.strip().split("\t", 1)[0]
                    if len(word) == 2 and word[0] in prefixes and "一" <= word[1] <= "鿿":
                        results[word[0]][word[1]] = None
    return results


def propose_endings(text, next_line, words):
    prefix = ending_prefix(text)
    if not prefix:
        return []
    # List items followed by another numbered item usually take a semicolon.
    more = bool(re.match(r"^\d+、", text) and re.match(r"^\d+、", next_line))
    mark = "；" if more else "。"
    return [
        dict(
            text=text[:-3] + c + "）" + mark,
            position=len(text) - 2,
            phrase=prefix + c,
            punctuation=mark,
            rule="next_list_item" if more else "end_of_sentence",
        )
        for c in words.get(prefix, ())
    ]


def measure_alternatives(image, row, grid, font, font_index, base, proposals, half_end):
    """Recompute locations from the leading pen and the font's fractional advances."""
    if not row["candidates"] or not base or not proposals:
        return None, []
    path = row["candidates"][0]
    chars = "".join(dict.fromkeys(base + "".join(item["text"] for item in proposals)))
    bank = FontBank(font, font_index, chars)
    cfg = Layout(**row["layout"])
    obs, x0, ys = _observations(
        image, row["box"], grid["step"], grid["origin"], row["bg"], row["fg"]
    )
    proj = _Projection(bank, cfg, obs, ys, grid["step"], "point")
    try:

        def measure(text):
            return score_layout(proj, row["box"], x0, text, path, half_end)

        reference = measure(base)
        if reference is None:
            return None, []
        records = []
        for item in proposals:
            score = measure(item["text"])
            record = dict(**item, measurement=score)
            if score is not None:
                record.update(
                    delta=score["score"] - reference["score"],
                    ink_delta=score["visual"] - reference["visual"],
                )
            records.append(record)
        return reference, records
    finally:
        proj.clear()


def choose(text, records, max_delta=2.0, min_gap=1.0):
    """Require an isolated, context-supported fit and limit total and pixel loss."""
    if not all(math.isfinite(v) and v >= 0 for v in (max_delta, min_gap)):
        raise ValueError("limits must be nonnegative and finite")
    measured = sorted(
        (e for e in records if e["measurement"] is not None), key=lambda e: e["delta"]
    )
    if not measured:
        return text, "no_scored_proposal"
    first = measured[0]
    if max(first["delta"], first["ink_delta"]) > max_delta:
        return text, "insufficient_fit"
    if len(measured) > 1 and measured[1]["delta"] - first["delta"] <= min_gap:
        return text, "competing_proposals"
    return first["text"], "accepted"


def load_job(job_path, joint_path, prediction):
    job, joint, pred = map(read_json, (job_path, joint_path, prediction))
    image_path = resolve(job_path.parent, job["image"])
    font = resolve(job_path.parent, job["font"])
    for file, key in [
        (job_path, "job_sha256"),
        (image_path, "input_sha256"),
        (font, "font_sha256"),
    ]:
        if digest(file) != joint[key]:
            raise ValueError("任务、字体或图像与测量不符")
    if job["mode"] != "point" or joint["mode"] != "point" or "width_first" not in joint:
        raise ValueError("此复核只支持按字宽搜索的 point 任务")
    ids = [r["id"] for r in joint["lines"]]
    if not isinstance(pred, dict) or set(pred) != set(ids) or len(set(ids)) != len(ids):
        raise ValueError("预测行号与测量不符")
    for row in joint["lines"]:
        text = pred[row["id"]]
        want = row["count"] if row["candidates"] else 0
        if not isinstance(text, str) or len(text) != want:
            raise ValueError("预测字数与测量不符")
    with Image.open(image_path) as f:
        image = f.convert("RGB")
    return joint, pred, image, font


def run_reflow(job_path, joint_path, prediction, out, *, rime=None, dictionaries=()):
    joint, pred, image, font = load_job(job_path, joint_path, prediction)
    if not rime and not dictionaries:
        raise ValueError("需要拼音表或词典")
    ids = [r["id"] for r in joint["lines"]]
    half = bool(joint["width_first"].get("half_end"))
    prefixes = {c for t in pred.values() if (c := ending_prefix(t))} if half else set()
    words = read_endings(dictionaries, prefixes)
    initials = (
        read_initials(rime)
        if rime and any(re.search("[A-Za-z]{3}", s) for s in pred.values())
        else {}
    )
    output = {}
    charset = set(joint["charset"])
    audit = []
    for i, row in enumerate(joint["lines"]):
        k = row["id"]
        text = pred[k]
        proposals = propose_initials(text, [pred[q] for q in ids if q != k], initials)
        for entry in proposals:
            entry["kind"] = "initials"
        next_line = pred[ids[i + 1]] if i + 1 < len(ids) else ""
        if half:
            proposals.extend(
                item | dict(kind="ending") for item in propose_endings(text, next_line, words)
            )
        proposals = [v for v in proposals if set(v["text"]) <= charset]
        base, records = measure_alternatives(
            image, row, joint["grid"], font, joint["font_index"], text, proposals, half
        )
        selected, reason = choose(text, records)
        output[k] = selected
        audit.append(
            dict(
                id=k,
                original=text,
                selected=selected,
                reference=base,
                reason=reason,
                proposals=records,
            )
        )
    inputs = dict(
        job_sha256=digest(job_path),
        joint_sha256=digest(joint_path),
        prediction_sha256=digest(prediction),
        dictionary=[digest(f) for f in dictionaries],
        rime_sha256=digest(rime) if rime else None,
    )
    fresh(out)
    write_json(out / "prediction.json", output)
    write_json(out / "audit.json", dict(inputs=inputs, lines=audit))
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job_path", type=Path)
    p.add_argument("joint_path", type=Path)
    p.add_argument("prediction", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--rime", type=Path)
    p.add_argument("--dictionary", type=Path, action="append", dest="dictionaries", default=[])
    run_reflow(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    main()
