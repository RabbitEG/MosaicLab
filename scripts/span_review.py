"""Check contiguous replacements against a frozen single-image prediction."""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import span_pll  # noqa: E402
import span_proposals  # noqa: E402
from layout_review import model_files  # noqa: E402
from masked_local import load_model, read_vocab  # noqa: E402
from rerank_local import LocalCausalScorer  # noqa: E402

from mosaiclab import span_repeat, spans  # noqa: E402
from mosaiclab.workflow import digest, fresh, write_json  # noqa: E402


def alternatives(pred, items):
    """Apply each change separately to the immutable original, preserving line breaks."""
    raw = "中文聊天记录：\n"
    offset = []
    for s in pred.values():
        offset.extend(range(len(raw), len(raw) + len(s)))
        raw += s
        if len(s) < 32:
            raw += "\n"
    raw += "\n"
    result = [raw]
    for c in items:
        start = offset[c["i"]]
        stop = start + len(c["old"])
        if raw[start:stop] != c["old"] or len(c["old"]) != len(c["new"]):
            raise ValueError("candidate does not match source")
        result.append(raw[:start] + c["new"] + raw[stop:])
    return result


def ranges(before, after):
    """Score all differing tokens and up to eight common suffix tokens."""
    common = 0
    size = min(len(before), len(after))
    while common < size and before[common] == after[common]:
        common += 1
    if common == 0:
        raise ValueError("model inputs must have a common prefix")
    tail = 0
    while tail < size - common and before[-tail - 1] == after[-tail - 1]:
        tail += 1
    skip = max(0, tail - 8)
    return common, len(before) - skip, len(after) - skip


def deltas(engine, strings):
    """Limit logits to the portion under comparison, including token boundary changes."""
    import torch

    seq = engine.tokenizer(strings, add_special_tokens=False).input_ids
    net = engine.model
    base = seq[0]
    intervals = [ranges(base, t) for t in seq[1:]]
    lengths = [len(base)] + [end for _, _, end in intervals]
    limit = getattr(net.config, "max_position_embeddings", None)
    if limit is not None and max(lengths) > limit:
        raise ValueError("same-image prompt exceeds causal model context")
    # Qwen2 has a linear output head. Other families may transform their logits,
    # so run their full forward method one sequence at a time to bound memory.
    linear = getattr(net.config, "model_type", None) == "qwen2"
    batch = engine.batch_size if linear else 1
    log_probs = []
    with torch.inference_mode():
        for start in range(0, len(seq), batch):
            group = seq[start : start + batch]
            lens = lengths[start : start + len(group)]
            ids = torch.zeros((len(group), max(lens)), dtype=torch.long)
            for j, (row, stop) in enumerate(zip(group, lens, strict=True)):
                ids[j, :stop] = torch.tensor(row[:stop])
            if linear:
                hidden = net.model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state
            else:
                full = net(input_ids=ids[:, :-1], use_cache=False).logits
            for j, stop in enumerate(lens):
                first = 1 if start + j == 0 else intervals[start + j - 1][0]
                probs = []
                for x in range(first, stop, 32):
                    y = min(x + 32, stop)
                    if linear:
                        logits = net.lm_head(hidden[j, x - 1 : y - 1])
                    else:
                        logits = full[j, x - 1 : y - 1]
                    scores = logits.float().log_softmax(-1).gather(-1, ids[j, x:y, None]).flatten()
                    probs.extend(scores.tolist())
                log_probs.append(probs)
    return [
        sum(values) - sum(log_probs[0][a - 1 : b - 1])
        for values, (a, b, _) in zip(log_probs[1:], intervals, strict=True)
    ]


def run(
    folder,
    reading,
    out,
    bert,
    causal,
    *,
    bf16=False,
    threads=4,
    margin=3.0,
    second_pass=False,
    repeats=False,
    keep_skipped=False,
):
    if threads < 1 or not math.isfinite(margin) or margin < 0:
        raise ValueError("expected positive thread count and nonnegative margin")
    mode, pred, chars, matrices, hashes = spans.load_inputs(folder, reading)
    vocab = read_vocab(bert / "vocab.txt")
    model = load_model(bert, threads)
    import torch
    import transformers

    min_context = 36 if repeats else 35
    if len(vocab) != model.config.vocab_size or model.config.max_position_embeddings < min_context:
        raise ValueError("incompatible masked language model")
    if bf16:
        model = model.bfloat16()
    engine = None
    rounds = []
    result = pred
    for turn in range(2 if second_pass else 1):
        data = spans.prepare(result, chars, matrices, vocab, mode)
        raw = span_proposals.propose(model, vocab, data) if data["alpha"] else []
        eligible = [x for x in raw if spans.supported(x, mode)]
        checks = span_pll.score(model, vocab, data, eligible) if eligible else []
        trials = []
        for x, check in zip(eligible, checks, strict=True):
            metrics = spans.local_gain(x, check)
            if metrics["floor"] >= -5 and metrics["masked"] >= 1:
                trials.append(dict(**x, **metrics))
        causal_scores = []
        if trials:
            if engine is None:
                engine = LocalCausalScorer(causal, 6, threads)
                if bf16:
                    engine.model = engine.model.bfloat16()
            causal_scores = deltas(engine, alternatives(result, trials))
        updated, ranked = spans.select(
            result, trials, causal_scores, margin=margin, second=turn == 1
        )
        rounds.append(
            dict(proposed=len(raw), screened=len(eligible), ranked=ranked, prediction=updated)
        )
        if keep_skipped:
            rounds[-1]["skipped"] = spans.skipped_proposals(result, raw, mode, ranked)
        if result == updated:
            break
        result = updated
    repeat_audit = None
    if repeats:
        data = spans.prepare(result, chars, matrices, vocab, mode)

        def complete(alt):
            return span_proposals.propose(model, vocab, alt, width=8, max_span=6)

        items = span_repeat.expand(result, data, vocab, complete)
        if items:
            checks = span_pll.score(model, vocab, data, items)
            trials = [
                dict(**x, **spans.local_gain(x, s)) for x, s in zip(items, checks, strict=True)
            ]
            if engine is None:
                engine = LocalCausalScorer(causal, 6, threads)
                if bf16:
                    engine.model = engine.model.bfloat16()
            scores = deltas(engine, alternatives(result, trials))
            result, repeat_audit = span_repeat.choose(result, trials, scores, margin)
        else:
            repeat_audit = []
    fresh(out)
    write_json(out / "prediction.json", result)
    write_json(
        out / "review.json",
        dict(
            mode=mode,
            inputs=hashes,
            bert=model_files(bert),
            causal=model_files(causal) if engine is not None else None,
            torch=torch.__version__,
            transformers=transformers.__version__,
            bf16=bf16,
            threads=threads,
            margin=margin,
            second_pass=second_pass,
            rounds=rounds,
            repeat_review=repeat_audit,
            prediction_sha256=digest(out / "prediction.json"),
        ),
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path, help="layouts or phase table")
    parser.add_argument(
        "reading", type=Path, help="corresponding layout_review or context_local --phase output"
    )
    parser.add_argument("--bert", type=Path, required=True)
    parser.add_argument("--causal", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--margin", type=float, default=3.0)
    parser.add_argument(
        "--second-pass",
        action="store_true",
        help="try a stricter second review with the updated context",
    )
    parser.add_argument(
        "--repeats", action="store_true", help="allow longer completions seeded by two other lines"
    )
    parser.add_argument(
        "--keep-skipped", action="store_true", help="log proposals filtered before causal scoring"
    )
    run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
