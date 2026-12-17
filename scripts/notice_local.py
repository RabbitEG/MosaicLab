#!/usr/bin/env python3
"""Optional CPU refinement of Chinese notices, using a frozen substitution table.

Only the supplied predictions and the table are visible to this stage. Context
outside the current line stays frozen. Within the line each uncertain position
is represented by a blend of candidate embeddings and the mask embedding.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from masked_local import (
    FIELDS,
    PUNCTUATION,
    chinese,
    load_inputs,
    load_model,
    notice_context,
    read_vocab,
)
from phrase_overlap import phrase_weights, visual_overlap


def select_positions(text, costs, indices, alphabet):
    """Freeze dates, unsupported characters and empty visual candidate sets."""
    fixed = {i for match in FIELDS.finditer(text) for i in range(*match.span())}
    return [
        i
        for i, c in enumerate(text)
        if i not in fixed
        and c in indices
        and np.isfinite(costs[i, indices[c]])
        and (costs[i, alphabet] <= 19).any()
    ]


def close_title(text, costs, indices):
    """Resolve an unmatched title bracket only in a punctuation tie."""
    if (
        len(text) > 2
        and text.startswith("【")
        and text.count("【") == 1
        and "】" not in text
        and text[-1] in "。，；："
        and "】" in indices
        and text[-1] in indices
        and costs[-1, indices["】"]] == costs[-1, indices[text[-1]]] == 0
    ):
        return text[:-1] + "】"
    return text


def line_scores(model, vector, positions, tokens, mask, batch):
    import torch

    parts = []
    for start in range(0, len(positions), batch):
        at = positions[start : start + batch]
        rows = torch.arange(len(at))
        inputs = vector.expand(len(at), -1, -1).clone()
        inputs[rows, at] = mask
        state = model.bert(inputs_embeds=inputs).last_hidden_state
        parts.append(model.cls(state[rows, at])[:, tokens])
    return torch.cat(parts)


def decode(model, vocab, meta, pred, arrays, batch):
    import torch

    order = [row["id"] for row in meta["lines"]]
    texts = [pred[key] for key in order]
    raw = "".join(texts)
    if not raw:
        return pred, []
    cs = meta["charset"]
    columns = [j for j, c in enumerate(cs) if c in vocab and (chinese(c) or c in PUNCTUATION)]
    if not columns:
        return pred, []
    chars = [cs[j] for j in columns]
    indices = {cs[j]: j for j in columns}
    lookup = {c: i for i, c in enumerate(chars)}
    tokens = torch.tensor([vocab[c] for c in chars])
    emb = model.bert.embeddings.word_embeddings.weight
    mask = emb[vocab["[MASK]"]]
    glyph = emb[tokens]

    def encode(text):
        return [vocab.get(c.lower(), vocab["[UNK]"]) for c in text]

    segments = []
    offset = 0
    for j, (key, text) in enumerate(zip(order, texts)):
        active = select_positions(text, arrays[key], indices, columns)
        if active:
            before, after = notice_context(texts, j, 24)
            seq = [vocab["[CLS]"]] + encode(before + text + after) + [vocab["[SEP]"]]
            if len(seq) > model.config.max_position_embeddings:
                raise ValueError("行及前后文超出模型最大输入长度")
            local = torch.tensor(active)
            segments.append((key, text, active, local + len(before) + 1, local + offset, emb[seq]))
        offset += len(text)
    if not segments:
        return pred, []

    costs = np.concatenate([arrays[key] for key in order])[:, columns]
    overlap = visual_overlap(costs)
    observed = torch.tensor(costs, dtype=torch.float32)
    visual = observed.clamp_max(12) + 0.15 * observed
    visual[observed > 19] = torch.inf
    visual += torch.tensor([0.4 * (c in PUNCTUATION) for c in chars])
    # Frozen digit, emoji and incompatible slots must not produce NaN rows.
    visual[~torch.isfinite(visual.min(-1).values)] = 0
    original = torch.tensor([lookup.get(c, 0) for c in raw])
    history = []
    last = raw
    for use_overlap in (False, True):
        current = emb[encode(last)].clone()
        for iteration in range(4):
            lm = torch.zeros_like(visual)
            for _, _, _, positions, glob, context in segments:
                vec = context.clone()
                vec[positions] = current[glob]
                lm[glob] = line_scores(model, vec, positions, tokens, mask, batch)
            scores = 0.72 * lm - visual
            matches = []
            if use_overlap:
                weights, matches = phrase_weights(overlap, last, chars)
                support = torch.from_numpy(weights) @ torch.softmax(scores / 1.2, -1)
                scores += 0.85 * torch.log1p(support * len(chars) * 0.2)
            temperature = (1.1 if use_overlap else 1.2) - 0.12 * iteration
            prob = torch.softmax(scores / temperature, -1)
            strength, choice = prob.max(-1)
            mix = strength[:, None].pow(0.65)
            current = mix * (prob @ glyph) + (1 - mix) * mask
            guesses = pred.copy()
            for key, text, active, _, glob, _ in segments:
                updated = list(text)
                for k, index in zip(glob, active):
                    if scores[k, choice[k]] >= scores[k, original[k]] + 0.8:
                        updated[index] = chars[choice[k]]
                guesses[key] = "".join(updated)
            last = "".join(guesses[key] for key in order)
            history.append(
                dict(
                    overlap=use_overlap,
                    iteration=iteration + 1,
                    prediction=guesses,
                    matches=matches,
                )
            )
            print(f"第 {len(history)} 轮，候选重复片段 {len(matches)} 组", flush=True)
    result = {key: close_title(guesses[key], arrays[key], indices) for key in order}
    return result, history


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("--prediction", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args(argv)
    if args.out.exists() or args.threads < 1 or args.batch_size < 1:
        p.error("请使用新目录，线程数与批量大小应为正整数")
    meta, pred, arrays = load_inputs(args.table, args.prediction)
    vocab = read_vocab(args.model / "vocab.txt")
    model = load_model(args.model, args.threads)
    if model.config.vocab_size != len(vocab):
        p.error("模型与词表不匹配")
    import torch

    with torch.inference_mode():
        result, history = decode(model, vocab, meta, pred, arrays, args.batch_size)
    changes = [
        dict(id=key, position=i + 1, before=x, after=y)
        for key, text in pred.items()
        for i, (x, y) in enumerate(zip(text, result[key], strict=True))
        if x != y
    ]
    audit = dict(
        rounds=history,
        changes=changes,
        prediction_sha256=hashlib.sha256(args.prediction.read_bytes()).hexdigest(),
        deltas_sha256=hashlib.sha256((args.table / "deltas.npz").read_bytes()).hexdigest(),
        substitutions_sha256=hashlib.sha256(
            (args.table / "substitutions.json").read_bytes()
        ).hexdigest(),
        title_corrected=[k for k in pred if history and history[-1]["prediction"][k] != result[k]],
    )
    args.out.mkdir(parents=True)
    for name, data in (("prediction", result), ("audit", audit)):
        (args.out / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
