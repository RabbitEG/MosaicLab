#!/usr/bin/env python3
"""Revisit complete dictionary matches proposed by at least one reviewer."""

import argparse
import math
from pathlib import Path

import numpy as np
from masked_local import load_model, masked_scores, notice_context, read_vocab

from mosaiclab.clues import load_substitutions
from mosaiclab.workflow import digest, fresh, read_json, write_json


def candidates(text, line, chars, matrix, limit, proposals):
    """Require whole-word support. Never infer dictionary uniqueness after truncation."""
    index = {c: i for i, c in enumerate(chars)}
    for span in line["spans"]:
        n, start = span["length"], span["position"] - 1
        end = start + n
        words = span["words"]
        count = span.get("count")
        if (
            n < 2
            or start < 0
            or end > len(text)
            or type(count) is not int
            or not words
            or count < len(words)
            or span.get("truncated") != (count > len(words))
            or any(len(w) != n for w in words)
        ):
            raise ValueError("需要完整的词组计数和有效的词组位置，请重新生成 clues.json")
        original = text[start:end]
        for word in words:
            if word == original:
                continue
            voters = [
                i for i, w in enumerate(proposals, 1) if w is not None and w[start:end] == word
            ]
            if not voters:
                continue
            item = dict(
                position=start + 1, original=original, word=word, word_count=count, voters=voters
            )
            if any(c not in index for c in word + original):
                yield item | dict(reason="unknown_character")
                continue

            def cost(w):
                return np.array([matrix[start + j, index[c]] for j, c in enumerate(w)], float)

            old, new = cost(original), cost(word)
            if not np.isfinite(old).all() or not np.isfinite(new).all() or np.max(new) > limit:
                yield item | dict(reason="outside_evidence")
                continue
            # A strict visual gain is required unless a longer word is unique
            # among all entries at the same start and length.
            item["delta"] = float(np.sum(new - old))
            if item["delta"] >= 0 and not (n >= 3 and count == 1):
                yield item | dict(reason="insufficient_visual_support")
                continue
            yield item | dict(reason="pending")


def apply_words(text, items, score):
    """Compare each candidate against the same frozen line. Reject conflicts."""
    edits = []
    for entry in items:
        if entry["reason"] != "pending":
            continue
        start = entry["position"] - 1
        word = entry["word"]
        end = start + len(word)
        changed = [i for i in range(start, end) if text[i] != word[i - start]]
        proposal = text[:start] + word + text[end:]
        lo, hi = max(min(changed) - 2, 0), min(max(changed) + 3, len(text))
        delta = score(text, proposal, lo, hi)
        if delta is None:
            entry["reason"] = "missing_vocabulary"
            continue
        gain = float(sum(delta[i - lo] for i in changed))
        context = float(sum(delta))
        if not math.isfinite(gain) or not math.isfinite(context):
            raise ValueError("non-finite model score")
        entry.update(gain=gain, context_gain=context)
        if min(gain, context) < 2 or context <= entry["delta"]:
            entry["reason"] = "context_rejected"
            continue
        edits.append((entry, start, end, proposal))
    selected = list(text)
    for item, start, end, proposal in edits:
        for _, other_start, other_end, other in edits:
            lo, hi = max(start, other_start), min(end, other_end)
            if lo < hi and proposal[lo:hi] != other[lo:hi]:
                item["reason"] = "conflict"
                break
        else:
            selected[start:end] = proposal[start:end]
            item["reason"] = "accepted"
    return "".join(selected)


def scorer(model, vocab, before, after):
    def compare(text, proposal, lo, hi):
        if any(
            c.lower() not in vocab
            for i in range(lo, hi)
            if text[i] != proposal[i]
            for c in (text[i], proposal[i])
        ):
            return None

        def predict(s):
            scores = masked_scores(
                model, vocab, s[lo:hi], before=before + s[:lo], after=s[hi:] + after
            )
            ids = [vocab.get(c.lower(), vocab["[UNK]"]) for c in s[lo:hi]]
            return scores[np.arange(hi - lo), ids].astype(float)

        return predict(proposal) - predict(text)

    return compare


def review(folder, clues, prediction, proposals, out, model_path, threads=4):
    table, matrices = load_substitutions(folder)
    data = read_json(clues)
    inputs = {name: digest(folder / name) for name in ("substitutions.json", "deltas.npz")}
    if data.get("mode") != "substitute" or any(
        data["inputs"].get(k) != v for k, v in inputs.items()
    ):
        raise ValueError("候选与混排证据哈希不符")
    inputs.update(
        clues=digest(clues),
        prediction=digest(prediction),
        proposals=[digest(path) for path in proposals],
    )
    if not proposals or len(set(path.resolve() for path in proposals)) != len(proposals):
        raise ValueError("缺少提案或重复文件")
    pred = read_json(prediction)
    ids = [row["id"] for row in table["lines"]]
    chars = table["charset"]
    limit = table["limit"]
    if (
        len(set(ids)) != len(ids)
        or not isinstance(pred, dict)
        or set(pred) != set(ids)
        or not chars
        or len(set(chars)) != len(chars)
        or not math.isfinite(limit)
        or limit < 0
        or [r["id"] for r in data["lines"]] != ids
    ):
        raise ValueError("行号、字表或门槛错误")
    models = [read_json(f) for f in proposals]
    if any(
        not isinstance(m, dict)
        or not set(m).intersection(ids)
        or any(not isinstance(m[k], str) for k in m)
        for m in models
    ):
        raise ValueError("提案须为行号到文本的映射")
    output = {}
    audit = []
    texts = [pred[k] for k in ids]
    for ident, s, matrix, line in zip(ids, texts, matrices, data["lines"], strict=True):
        if (
            not isinstance(s, str)
            or len(s) != len(matrix)
            or len(s) != len(line["slots"])
            or limit != line["limit"]
            or np.isnan(matrix).any()
            or (matrix < 0).any()
        ):
            raise ValueError("混排字数、代价或门槛不一致")
        valid = [m.get(ident) if len(m.get(ident, "")) == len(s) else None for m in models]
        items = list(candidates(s, line, chars, matrix, limit, valid))
        audit.append(dict(id=ident, original=s, items=items))
    vocab = read_vocab(model_path / "vocab.txt")
    model = load_model(model_path, threads)
    inputs["vocab"] = digest(model_path / "vocab.txt")
    inputs["model"] = {f.name: digest(f) for f in sorted(model_path.glob("*.safetensors"))}
    for j, row in enumerate(audit):
        before, after = notice_context(texts, j, width=15)
        result = apply_words(row["original"], row["items"], scorer(model, vocab, before, after))
        row["selected"] = result
        output[row["id"]] = result
    fresh(out)
    write_json(out / "prediction.json", output)
    write_json(out / "audit.json", dict(inputs=inputs, lines=audit))
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("clues", type=Path)
    p.add_argument("prediction", type=Path)
    p.add_argument("proposals", type=Path, nargs="+")
    p.add_argument("--model", dest="model_path", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    review(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    main()
