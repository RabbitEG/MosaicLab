#!/usr/bin/env python3
"""Rerank complete joint-decoder candidates using a local causal language model.

The model and tokenizer are loaded locally. Nothing reads reference transcripts.
This script is optional and its runtime dependencies are not part of MosaicLab.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path


def shared_prefix_length(sequences):
    """Return the number of identical leading token ids across all sequences."""
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError("token sequences must be nonempty")
    for i, tokens in enumerate(zip(*sequences)):
        if len(set(tokens)) != 1:
            return i
    return min(map(len, sequences))


def latin_boundaries(text):
    """Count transitions into and out of ASCII letter runs inside a line."""
    flags = [c.isascii() and c.isalpha() for c in text]
    return sum(left != right for left, right in zip(flags, flags[1:]))


def rerank_candidates(candidates, language_scores, alpha, latin_penalty=0.0):
    """Apply a language score to already measured candidates with stable ties."""
    if not math.isfinite(latin_penalty) or latin_penalty < 0:
        raise ValueError("invalid Latin boundary penalty")
    if len(candidates) != len(language_scores) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("invalid language scores or weight")
    if not candidates:
        return []
    baseline = float(language_scores[0])
    if not math.isfinite(baseline):
        raise ValueError("language scores must be finite")
    result = []
    for index, (candidate, lm) in enumerate(zip(candidates, language_scores), 1):
        if not isinstance(candidate, dict) or not isinstance(candidate.get("text"), str):
            raise ValueError("candidate must have a text string")
        cost = float(candidate["cost"])
        lm = float(lm)
        if not math.isfinite(cost) or not math.isfinite(lm):
            raise ValueError("candidate scores must be finite")
        delta = lm - baseline
        penalty = latin_penalty * latin_boundaries(candidate["text"])
        result.append(
            {
                "text": candidate["text"],
                "joint_rank": index,
                "cost": cost,
                "language_score": lm,
                "language_delta": delta,
                "boundary_cost": penalty,
                "score": -cost + alpha * delta - penalty,
            }
        )
    return sorted(result, key=lambda row: -row["score"])


def include_symbols(candidates, spans, top):
    """Replace monochrome placeholders using independently scored colour glyphs."""
    for span in spans:
        pos, choices = span["position"], span["matches"]
        if not choices:
            continue
        variants = {}
        baseline = float(choices[0]["error"])
        for row in candidates:
            text = row["text"]
            if not 0 <= pos < len(text):
                raise ValueError("colour symbol index out of bounds")
            for choice in choices[:top]:
                string = text[:pos] + choice["character"] + text[pos + 1 :]
                penalty = 10 * (float(choice["error"]) - baseline) / max(baseline, 1.0)
                cost = row["cost"] + penalty
                variants[string] = min(variants.get(string, math.inf), cost)
        best = sorted(variants.items(), key=lambda pair: pair[1])[:top]
        candidates = [{"text": t, "cost": c} for t, c in best]
    return candidates


def process_lines(lines, scorer, top, alpha, context_chars, latin_penalty=0.0):
    """Keep the original top candidate as context and return scores and choices."""
    if not isinstance(lines, list) or top < 1 or context_chars < 0:
        raise ValueError("invalid lines, top, or context length")
    seen = set()
    prediction, records = {}, []
    previous = ""
    for line in lines:
        if not isinstance(line, dict) or not isinstance(line.get("id"), str):
            raise ValueError("each line must have a string id")
        row_id = line["id"]
        if row_id in seen:
            raise ValueError("line ids must be unique")
        seen.add(row_id)
        raw_candidates = line.get("candidates")
        if not isinstance(raw_candidates, list):
            raise ValueError("candidates must be a list")
        candidates = include_symbols(raw_candidates[:top], line.get("symbols", []), top)
        context = previous[-context_chars:] if context_chars else ""
        if candidates:
            scores = scorer([candidate["text"] for candidate in candidates], context)
            ranked = rerank_candidates(candidates, scores, alpha, latin_penalty)
            prediction[row_id] = ranked[0]["text"]
            previous = candidates[0]["text"]
        else:
            ranked = []
            prediction[row_id] = ""
            previous = ""
        records.append({"id": row_id, "context": context, "candidates": ranked})
    return prediction, records


class LocalCausalScorer:
    def __init__(self, model_path, batch_size, threads):
        # Set before importing Hugging Face libraries. The explicit local-only flag
        # below independently enforces local resolution.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                str(model_path), local_files_only=True, torch_dtype=torch.float32
            )
            .to("cpu")
            .eval()
        )
        self.batch_size = batch_size
        self.torch_version = torch.__version__
        import transformers

        self.transformers_version = transformers.__version__

    def __call__(self, sentences, context):
        torch = self.torch
        prefix = "中文聊天记录：\n" + (context + "\n" if context else "")
        sequences = [
            self.tokenizer.encode(prefix + text, add_special_tokens=False) for text in sentences
        ]
        common = shared_prefix_length(sequences)
        if common < 1:
            raise ValueError("the token sequences must share an initial token")
        padding = self.tokenizer.pad_token_id
        if padding is None:
            padding = self.tokenizer.eos_token_id
        if padding is None:
            raise ValueError("model needs a pad or end-of-sequence token")
        scores = []
        with torch.inference_mode():
            for i in range(0, len(sequences), self.batch_size):
                chunk = sequences[i : i + self.batch_size]
                length = max(map(len, chunk))
                ids = torch.full((len(chunk), length), padding, dtype=torch.long)
                attention = torch.zeros_like(ids)
                for row, seq in enumerate(chunk):
                    ids[row, : len(seq)] = torch.tensor(seq)
                    attention[row, : len(seq)] = 1
                logits = self.model(input_ids=ids, attention_mask=attention, use_cache=False).logits
                token_logits = logits[:, :-1, :]
                chosen = token_logits.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
                probabilities = chosen - torch.logsumexp(token_logits, dim=-1)
                positions = torch.arange(1, length).unsqueeze(0)
                valid = (positions >= common) & (positions < attention.sum(1).unsqueeze(1))
                scores.extend((probabilities * valid).sum(-1).tolist())
        return scores


def main(argv=None):
    p = argparse.ArgumentParser(description="用本地因果语言模型重排完整候选句")
    p.add_argument("joint", type=Path, help="联合搜索生成的 joint.json")
    p.add_argument("--model", type=Path, required=True, help="本地模型目录")
    p.add_argument("--out", type=Path, required=True, help="空输出目录")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument(
        "--latin-penalty", type=float, default=0.0, help="英文字母和其他字符切换时的额外代价"
    )
    p.add_argument("--context-chars", type=int, default=80)
    a = p.parse_args(argv)
    if (
        a.top < 1
        or a.batch_size < 1
        or a.threads < 1
        or a.context_chars < 0
        or not math.isfinite(a.alpha)
        or a.alpha < 0
        or not math.isfinite(a.latin_penalty)
        or a.latin_penalty < 0
    ):
        p.error("top、batch-size 和 threads 必须为正，其他参数须为非负有限值")
    if not a.model.is_dir():
        p.error("model 必须是本地模型目录")
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error("输出目录必须为空，避免复用旧结果")
    raw = a.joint.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("lines"), list):
        p.error("joint.json 缺少 lines 列表")
    scorer = LocalCausalScorer(a.model.resolve(), a.batch_size, a.threads)
    predictions, records = process_lines(
        data["lines"], scorer, a.top, a.alpha, a.context_chars, a.latin_penalty
    )
    a.out.mkdir(parents=True, exist_ok=True)
    config = a.model / "config.json"
    details = {
        "joint_sha256": hashlib.sha256(raw).hexdigest(),
        "model": a.model.name,
        "model_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()
        if config.is_file()
        else None,
        "torch_version": scorer.torch_version,
        "transformers_version": scorer.transformers_version,
        "top": a.top,
        "alpha": a.alpha,
        "latin_penalty": a.latin_penalty,
        "batch_size": a.batch_size,
        "threads": a.threads,
        "context_chars": a.context_chars,
        "lines": records,
    }
    (a.out / "prediction.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (a.out / "rerank.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已重排 {len(records)} 行，结果写入 {a.out}")


if __name__ == "__main__":
    main()
