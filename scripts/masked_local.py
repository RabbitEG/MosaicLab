#!/usr/bin/env python3
"""Optional local masked-language-model review of visual substitutions."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np


def read_vocab(path):
    """Keep Unicode line separator inside tokens, only LF separates tokens."""
    values = Path(path).read_text(encoding="utf-8").split("\n")
    if values[-1] == "":
        values.pop()
    if len(set(values)) != len(values):
        raise ValueError("vocab.txt 含重复 token")
    vocab = {value: i for i, value in enumerate(values)}
    if not {"[CLS]", "[SEP]", "[MASK]", "[UNK]"} <= vocab.keys():
        raise ValueError("词表缺少特殊 token")
    return vocab


def chinese(ch):
    return len(ch) == 1 and "\u4e00" <= ch <= "\u9fff"


PUNCTUATION = "，。？！（）：；【】、"
FIELDS = re.compile(r"[0-9]+(?:年|月|日)|（周.）|[0-9]+、")


def notice_context(lines, index, width=20):
    """Treat short lines as separate sentences. Longer lines may wrap."""
    before = "。".join(lines[:index])
    if index and len(lines[index - 1]) < 32:
        before += "。"
    after = "。".join(lines[index + 1 :])
    if index + 1 < len(lines) and len(lines[index]) < 32:
        after = "。" + after
    return before[-width:], after[:width]


def choose(
    text, costs, chars, vocab, logprobs, *, scale=2.5, margin=2.0, visual_limit=16.0, notices=False
):
    """Evaluate all edits using a frozen original line, return text and audit."""
    if (
        not math.isfinite(scale)
        or scale <= 0
        or not math.isfinite(margin)
        or margin < 0
        or not math.isfinite(visual_limit)
        or visual_limit < 0
    ):
        raise ValueError("scale 必须大于 0，margin 和 visual-limit 必须非负且有限")
    if costs.shape != (len(text), len(chars)) or logprobs.shape[0] != len(text):
        raise ValueError("矩阵与文本尺寸不一致")
    index = {c: i for i, c in enumerate(chars)}
    punctuation = PUNCTUATION if notices else ""
    eligible = [
        (j, vocab[c])
        for j, c in enumerate(chars)
        if (chinese(c) or c in punctuation) and c in vocab
    ]
    frozen = set()
    if notices:
        for field in FIELDS.finditer(text):
            frozen.update(range(field.start(), field.end()))
    result = list(text)
    changes = []
    for pos, original in enumerate(text):
        if (
            pos in frozen
            or not (chinese(original) or original in punctuation)
            or original not in index
            or original not in vocab
        ):
            continue
        oi = index[original]
        ov = vocab[original]
        original_delta = float(costs[pos, oi])
        if not math.isfinite(original_delta) or not math.isfinite(float(logprobs[pos, ov])):
            continue
        best = None
        for j, token in eligible:
            val = float(costs[pos, j])
            lm = float(logprobs[pos, token] - logprobs[pos, ov])
            if j == oi or not math.isfinite(val) or val > visual_limit or not math.isfinite(lm):
                continue
            if notices and pos == len(text) - 1 and chars[j] in "，、：":
                continue
            prior = 0.5 * ((original in punctuation) - (chars[j] in punctuation))
            gain = lm - (val - original_delta) / scale + prior
            language_floor = 1.0 if notices else margin
            if lm >= language_floor and gain >= margin and (best is None or gain > best[0]):
                best = (gain, j, val, lm)
        if best is not None:
            gain, j, val, lm = best
            result[pos] = chars[j]
            changes.append(
                {
                    "position": pos + 1,
                    "from": original,
                    "to": chars[j],
                    "visual_delta_original": original_delta,
                    "visual_delta_new": val,
                    "language_gain": lm,
                    "combined_gain": gain,
                }
            )
    return "".join(result), changes


def context_changes(text, costs, chars, vocab, logprobs, scale=2.5):
    """Veto the best combined alternative unless BOTH sources prefer it.

    Test the best first. Filtering to the low-cost set first would allow a
    runner-up to pass even when the preferred word conflicts with the image.
    """
    if (
        not math.isfinite(scale)
        or scale <= 0
        or costs.shape != (len(text), len(chars))
        or logprobs.shape[0] != len(text)
    ):
        raise ValueError("复核参数或矩阵尺寸不正确")
    available = {c: i for i, c in enumerate(chars) if chinese(c) and c in vocab}
    ids = np.array(list(available.values()), dtype=int)
    tokens = np.array([vocab[c] for c in available], dtype=int)
    updated = list(text)
    edits = []
    for i, c in enumerate(text):
        if c not in available:
            continue
        orig = available[c]
        prev = float(costs[i, orig])
        if not math.isfinite(prev) or prev <= 0:
            continue
        joint = logprobs[i, tokens] - costs[i, ids] / scale
        best = ids[joint.argmax()]
        after = float(costs[i, best])
        lm = float(logprobs[i, vocab[chars[best]]] - logprobs[i, vocab[c]])
        gain = lm + (prev - after) / scale
        if math.isfinite(lm) and lm > 0 and after < min(prev, 0.5) and gain >= 0.5:
            updated[i] = chars[best]
            edits.append(
                {
                    "position": i + 1,
                    "from": c,
                    "to": chars[best],
                    "visual_delta_original": prev,
                    "visual_delta_new": after,
                    "language_gain": lm,
                    "combined_gain": gain,
                }
            )
    return "".join(updated), edits


def load_inputs(folder, prediction):
    meta = json.loads((folder / "substitutions.json").read_text(encoding="utf-8"))
    if "deltas_sha256" in meta:
        with (folder / "deltas.npz").open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if meta["deltas_sha256"] != actual:
            raise ValueError("替换表与误差矩阵的哈希不一致")
    pred = json.loads(prediction.read_text(encoding="utf-8"))
    chars = meta.get("charset")
    lines = meta.get("lines")
    if (
        not isinstance(chars, str)
        or not chars
        or len(set(chars)) != len(chars)
        or not isinstance(lines, list)
    ):
        raise ValueError("substitutions.json 的 charset 或 lines 不合法")
    if not isinstance(pred, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in pred.items()
    ):
        raise ValueError("prediction 必须是行号到文本的 JSON 对象")
    ids = [line.get("id") for line in lines]
    if (
        any(not isinstance(i, str) for i in ids)
        or len(set(ids)) != len(ids)
        or set(pred) != set(ids)
    ):
        raise ValueError("预测行号必须与 substitutions.json 完全一致")
    arrays = {}
    with np.load(folder / "deltas.npz", allow_pickle=False) as archive:
        used = set()
        for line in lines:
            ident = line["id"]
            text = pred[ident]
            frozen = line.get("text")
            key = line.get("array")
            if not isinstance(frozen, str) or len(text) != len(frozen):
                raise ValueError(f"{ident} 预测与冻结文本长度不同")
            if not frozen and not key:
                arrays[ident] = np.empty((0, len(chars)))
                continue
            if not isinstance(key, str) or key in used or key not in archive:
                raise ValueError(f"{ident} 缺少唯一的 delta 数组")
            used.add(key)
            arr = np.asarray(archive[key], dtype=float)
            if (
                arr.shape != (len(text), len(chars))
                or np.isnan(arr).any()
                or np.isneginf(arr).any()
            ):
                raise ValueError(f"{ident} 的 delta 数组维度或内容无效")
            arrays[ident] = arr
        if used != set(archive.files):
            raise ValueError("deltas.npz 含未映射数组")
    return meta, pred, arrays


def load_model(path, threads):
    import torch
    from transformers import BertForMaskedLM

    torch.set_num_threads(threads)
    model = (
        BertForMaskedLM.from_pretrained(path, local_files_only=True, use_safetensors=True)
        .eval()
        .to("cpu")
    )
    return model


def masked_scores(model, vocab, text, batch_size=16, before="", after=""):
    import torch

    if len(text) + len(before) + len(after) + 2 > model.config.max_position_embeddings:
        raise ValueError("文本超出模型最大上下文长度")
    encoded = (
        [vocab["[CLS]"]]
        + [vocab.get(c.lower(), vocab["[UNK]"]) for c in before + text + after]
        + [vocab["[SEP]"]]
    )
    blocks = []
    with torch.inference_mode():
        for start in range(0, len(text), batch_size):
            positions = torch.arange(start, min(start + batch_size, len(text)))
            rows = torch.tensor(encoded, dtype=torch.long).expand(len(positions), -1).clone()
            rows[torch.arange(len(positions)), positions + 1 + len(before)] = vocab["[MASK]"]
            hidden = model.bert(rows).last_hidden_state
            logits = model.cls(hidden[torch.arange(len(positions)), positions + 1 + len(before)])
            blocks.append(logits.log_softmax(-1).cpu().numpy())
    return np.concatenate(blocks, axis=0) if blocks else np.empty((0, len(vocab)))


def main():
    parser = argparse.ArgumentParser(description="本地掩码模型校对视觉候选")
    parser.add_argument("substitute", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--scale", type=float, default=2.5)
    parser.add_argument("--margin", type=float, default=2.0)
    parser.add_argument("--visual-limit", type=float, default=16.0)
    parser.add_argument(
        "--notices", action="store_true", help="通知类点采样使用相邻行、常用标点和三轮复核"
    )
    parser.add_argument(
        "--context-check", action="store_true", help="用上下文复核，仅接受图像与语言均改善的替换"
    )
    args = parser.parse_args()
    if args.context_check and args.notices:
        parser.error("--context-check 与 --notices 不能同时使用")
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads 和 batch-size 必须为正整数")
    if args.out.exists():
        parser.error("输出目录已存在，请指定新的目录")
    meta, pred, arrays = load_inputs(args.substitute, args.prediction)
    vocab = read_vocab(args.model / "vocab.txt")
    model = load_model(args.model, args.threads)
    if model.config.vocab_size != len(vocab):
        raise ValueError("模型词表尺寸与 vocab.txt 不一致")
    audit = [
        dict(id=row["id"], frozen_text_matches=pred[row["id"]] == row["text"], changes=[])
        for row in meta["lines"]
    ]
    output = pred.copy()
    rounds = 3 if args.notices else 1
    for pass_id in range(rounds):
        previous = output.copy()
        lines = [previous[item["id"]] for item in audit]
        for i, item in enumerate(audit):
            ident = item["id"]
            text = previous[ident]
            before, after = (
                notice_context(lines, i) if args.notices or args.context_check else ("", "")
            )
            logprobs = masked_scores(model, vocab, text, args.batch_size, before, after)
            if args.context_check:
                new, changes = context_changes(
                    text, arrays[ident], meta["charset"], vocab, logprobs, args.scale
                )
            else:
                new, changes = choose(
                    text,
                    arrays[ident],
                    meta["charset"],
                    vocab,
                    logprobs,
                    scale=args.scale,
                    margin=args.margin,
                    visual_limit=args.visual_limit,
                    notices=args.notices,
                )
            output[ident] = new
            item["changes"].extend(dict(change, iteration=pass_id + 1) for change in changes)
            print(f"{ident} 第 {pass_id + 1} 轮替换 {len(changes)} 处", flush=True)
        if output == previous:
            break
    args.out.mkdir(parents=True)
    (args.out / "prediction.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "audit.json").write_text(
        json.dumps(
            {
                "scale": args.scale,
                "notices": args.notices,
                "context_check": args.context_check,
                "margin": 0.5 if args.context_check else args.margin,
                "visual_limit": 0.5 if args.context_check else args.visual_limit,
                "lines": audit,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
