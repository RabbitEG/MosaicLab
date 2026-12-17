#!/usr/bin/env python3
"""Offline supplemental review of narrowly over-limit majority character votes."""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

# Sibling scripts also import one another by their local module names.
_scripts = str(Path(__file__).resolve().parent)
if _scripts not in sys.path:
    sys.path.insert(0, _scripts)
_source = Path(__file__).resolve().parent.parent / "src"
if _source.is_dir() and str(_source) not in sys.path:
    sys.path.insert(0, str(_source))

from masked_local import load_model, notice_context, read_vocab  # noqa: E402
from rerank_local import LocalCausalScorer  # noqa: E402
from word_review import scorer  # noqa: E402

from mosaiclab.clues import load_substitutions  # noqa: E402
from mosaiclab.workflow import digest, fresh, read_json, write_json  # noqa: E402


def _han(char):
    return isinstance(char, str) and len(char) == 1 and "\u4e00" <= char <= "\u9fff"


def _is_hash(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _model_hashes(folder):
    if not folder.is_dir():
        raise ValueError(f"model directory not found: {folder}")
    return {
        str(path.relative_to(folder)): digest(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
        and path.suffix
        in {".json", ".txt", ".model", ".safetensors", ".tiktoken", ".vocab", ".merges", ".bin"}
    }


def _prepare(folder, audit_path, prediction):
    table, matrices = load_substitutions(folder)
    audit, current = read_json(audit_path), read_json(prediction)
    if not isinstance(table, dict) or not isinstance(audit, dict):
        raise ValueError("invalid substitution table or vote audit")
    chars, rows, limit = table.get("charset"), table.get("lines"), table.get("limit")
    if (
        not isinstance(chars, str)
        or not chars
        or len(chars) != len(set(chars))
        or not isinstance(rows, list)
        or isinstance(limit, bool)
        or not isinstance(limit, (int, float))
        or not math.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("invalid charset, lines or limit")
    ids = [row["id"] for row in rows]
    if (
        any(not isinstance(ident, str) for ident in ids)
        or len(set(ids)) != len(ids)
        or not isinstance(current, dict)
        or set(current) != set(ids)
        or not all(isinstance(s, str) for s in current.values())
    ):
        raise ValueError("prediction line ids or values differ")
    if (
        audit.get("substitutions_sha256") != digest(folder / "substitutions.json")
        or audit.get("deltas_sha256") != digest(folder / "deltas.npz")
        or isinstance(audit.get("limit"), bool)
        or audit.get("limit") != limit
        or not _is_hash(audit.get("prediction_sha256"))
    ):
        raise ValueError("vote audit evidence hashes or threshold differ")
    model_count, vote_lines = audit.get("model_count"), audit.get("lines")
    proposal_info = audit.get("proposals")
    if (
        type(model_count) is not int
        or model_count < 1
        or not isinstance(vote_lines, list)
        or not isinstance(proposal_info, list)
        or len(proposal_info) != model_count
        or any(
            not isinstance(item, dict)
            or type(item.get("model")) is not int
            or item.get("model") != i
            or not _is_hash(item.get("sha256"))
            for i, item in enumerate(proposal_info, 1)
        )
    ):
        raise ValueError("invalid vote audit model count or lines")
    if any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in vote_lines):
        raise ValueError("invalid vote audit lines")
    vote_index = {row["id"]: row for row in vote_lines}
    if len(vote_index) != len(vote_lines) or set(vote_index) != set(ids):
        raise ValueError("vote audit line ids differ")
    index = {c: i for i, c in enumerate(chars)}
    items = []
    for line_no, (row, matrix) in enumerate(zip(rows, matrices, strict=True)):
        ident = row["id"]
        text = current[ident]
        vote = vote_index[ident]
        old, selected, positions = vote.get("original"), vote.get("selected"), vote.get("positions")
        if (
            not isinstance(old, str)
            or not isinstance(selected, str)
            or not isinstance(positions, list)
            or len(text) != len(row["text"])
            or len(old) != len(text)
            or len(selected) != len(text)
            or np.isnan(matrix).any()
            or (matrix < 0).any()
        ):
            raise ValueError("vote line, prediction or cost matrix is invalid")
        reconstructed = list(old)
        seen = set()
        for entry in positions:
            if not isinstance(entry, dict):
                raise ValueError("invalid vote position")
            position, before, after = (
                entry.get("position"),
                entry.get("before"),
                entry.get("proposed"),
            )
            voters, votes = entry.get("voters"), entry.get("votes")
            if (
                type(position) is not int
                or not 1 <= position <= len(text)
                or position in seen
                or not isinstance(before, str)
                or len(before) != 1
                or not isinstance(after, str)
                or len(after) != 1
                or old[position - 1] != before
                or type(votes) is not int
                or not isinstance(voters, list)
                or any(type(v) is not int or not 1 <= v <= model_count for v in voters)
                or len(voters) != len(set(voters))
                or votes != len(voters)
                or votes < 2
                or votes <= model_count / 2
            ):
                raise ValueError("vote position, source character or majority is invalid")
            seen.add(position)
            value = float(matrix[position - 1, index[after]]) if after in index else math.inf
            reason, recorded = entry.get("reason"), entry.get("cost")
            if after not in index:
                expected, cost = "outside_charset", None
            elif not math.isfinite(value):
                expected, cost = "unsupported_or_unsampled", None
            elif value > limit:
                expected, cost = "above_limit", value
            else:
                expected, cost = ("unchanged" if before == after else "accepted"), value
            if cost is None:
                cost_matches = recorded is None
            else:
                cost_matches = (
                    not isinstance(recorded, bool)
                    and isinstance(recorded, (int, float))
                    and math.isfinite(recorded)
                    and recorded == cost
                )
            if reason != expected or not cost_matches:
                raise ValueError("vote audit disagrees with measured character cost")
            if reason == "accepted":
                reconstructed[position - 1] = after
            if reason != "above_limit" or not limit < value <= 2 * limit:
                continue
            if not (_han(before) and _han(after)) or before == after:
                continue
            if text[position - 1] != before:
                items.append(
                    dict(
                        id=ident,
                        position=position,
                        before=before,
                        proposed=after,
                        cost=value,
                        votes=votes,
                        reason="current_changed",
                    )
                )
                continue
            items.append(
                dict(
                    id=ident,
                    position=position,
                    before=before,
                    proposed=after,
                    cost=value,
                    votes=votes,
                    reason="pending",
                    line_index=line_no,
                )
            )
        if "".join(reconstructed) != selected:
            raise ValueError("vote selected text disagrees with recorded positions")
    return current, ids, items, audit["prediction_sha256"], float(limit)


def review(folder, vote_audit, prediction, model, causal, out, threads=4):
    """Score narrow visual exceptions against one frozen current prediction."""
    folder, vote_audit, prediction, model, causal, out = map(
        Path, (folder, vote_audit, prediction, model, causal, out)
    )
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be positive")
    current, ids, items, vote_prediction_sha256, visual_limit = _prepare(
        folder, vote_audit, prediction
    )
    model_files, causal_files = _model_hashes(model), _model_hashes(causal)
    vocab_path = model / "vocab.txt"
    if not vocab_path.is_file():
        raise ValueError("model vocab.txt not found")
    inputs = dict(
        substitutions_sha256=digest(folder / "substitutions.json"),
        deltas_sha256=digest(folder / "deltas.npz"),
        vote_sha256=digest(vote_audit),
        prediction_sha256=digest(prediction),
        vote_prediction_sha256=vote_prediction_sha256,
        model_files=model_files,
        causal_files=causal_files,
    )
    output = dict(current)
    if any(item["reason"] == "pending" for item in items):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        vocab = read_vocab(vocab_path)
        bert = load_model(model, threads)
        language = LocalCausalScorer(causal, 8, threads)
        texts = [current[ident] for ident in ids]
        for item in items:
            if item["reason"] != "pending":
                continue
            text, at = current[item["id"]], item["position"] - 1
            variant = text[:at] + item["proposed"] + text[at + 1 :]
            before, after = notice_context(texts, item.pop("line_index"), width=15)
            lo, hi = max(0, at - 2), min(len(text), at + 3)
            delta = scorer(bert, vocab, before, after)(text, variant, lo, hi)
            if delta is None:
                item["reason"] = "missing_vocabulary"
                continue
            delta = np.asarray(delta, dtype=float)
            if delta.shape != (hi - lo,) or not np.isfinite(delta).all():
                raise ValueError("invalid masked language scores")
            causal_scores = np.asarray(
                language([s + after[:8] + "\n" for s in (text, variant)], before), dtype=float
            )
            if causal_scores.shape != (2,) or not np.isfinite(causal_scores).all():
                raise ValueError("invalid causal language scores")
            char_gain, context_gain = float(delta[at - lo]), float(delta.sum())
            causal_gain = float(causal_scores[1] - causal_scores[0])
            if not all(math.isfinite(value) for value in (char_gain, context_gain, causal_gain)):
                raise ValueError("non-finite language score difference")
            item.update(bert=char_gain, around=context_gain, causal=causal_gain)
            item["reason"] = (
                "accepted"
                if min(char_gain, context_gain, causal_gain) >= 2
                else "language_rejected"
            )
            if item["reason"] == "accepted":
                changed = list(output[item["id"]])
                changed[at] = item["proposed"]
                output[item["id"]] = "".join(changed)
    fresh(out)
    write_json(out / "prediction.json", output)
    write_json(
        out / "audit.json",
        dict(
            inputs=inputs,
            visual_limit=visual_limit,
            max_visual_multiple=2,
            language_threshold=2,
            threads=threads,
            items=items,
        ),
    )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("vote_audit", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--causal", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    review(**vars(args))


if __name__ == "__main__":
    main()
