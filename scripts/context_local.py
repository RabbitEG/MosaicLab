"""Recheck sparse text with distributed masks and only context from the same image."""

import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from masked_local import FIELDS, PUNCTUATION, chinese, load_model, read_vocab  # noqa: E402

from mosaiclab.links import load_clues  # noqa: E402
from mosaiclab.workflow import digest, fresh, read_json, write_json  # noqa: E402


def consensus(history, original, margin=2.0):
    """Abstentions count toward the denominator. Several settings are not independent votes."""
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("invalid margin")
    gains = defaultdict(list)
    total = 0
    for step in history:
        for settings in step:
            total += 1
            seen = set()
            for pos, char, gain in settings:
                if (
                    type(pos) is not int
                    or not 0 <= pos < len(original)
                    or pos in seen
                    or not isinstance(char, str)
                    or len(char) != 1
                    or not math.isfinite(gain)
                ):
                    raise ValueError("invalid vote")
                seen.add(pos)
                if char != original[pos]:
                    gains[pos, char].append(gain)
    chars = list(original)
    changes = []
    for (i, c), values in sorted(gains.items()):
        median = statistics.median(values)
        if 3 * len(values) >= 2 * total and median >= margin:
            chars[i] = c
            changes.append(
                dict(
                    index=i,
                    before=original[i],
                    after=c,
                    support=len(values),
                    total=total,
                    median_gain=median,
                )
            )
    return "".join(chars), changes


def protect_repetitions(rows, original, proposed, edits):
    """Keep repeated Han trigrams when an unchanged copy survives on another line."""
    copies = defaultdict(set)
    spans = []
    offset = 0
    for row in rows:
        end = offset + len(row["slots"])
        for start in range(offset, end - 2):
            trigram = original[start : start + 3]
            if all(chinese(c) for c in trigram):
                if trigram == proposed[start : start + 3]:
                    copies[trigram].add(row["id"])
                else:
                    spans.append((row["id"], start, trigram))
        offset = end
    guarded = set()
    for key, start, trigram in spans:
        if copies[trigram] - {key}:
            guarded.update(range(start, start + 3))
    chars = list(proposed)
    keep, skipped = [], []
    for edit in edits:
        i = edit["index"]
        if i in guarded:
            chars[i] = original[i]
            skipped.append(edit)
        else:
            keep.append(edit)
    return "".join(chars), keep, skipped


def load_inputs(folder):
    root = folder / "reading"
    recipe = read_json(folder / "recipe.json")
    if recipe["route"] not in ("point", "samples"):
        raise ValueError("only single-image point or samples results are supported")
    samples = recipe["route"] == "samples"
    manifest = read_json(root / "pipeline.json")
    source = root / ("fixed" if samples else "substitute")
    packet = folder / "clues"
    info = read_json(packet / "clues.json")
    hashes = {}

    def verify(path, expected):
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"hash mismatch for {path.name}")
        hashes[str(path.relative_to(folder))] = actual

    verify(folder / "job.json", recipe["job_sha256"])
    verify(folder / "job.json", manifest["job_sha256"])
    stage = manifest["stages"][-1]
    if stage["name"] != manifest["final"]:
        raise ValueError("unexpected final stage")
    verify(root / "prediction.json", stage["sha256"])
    if info["inputs"].get("dictionary") or info["inputs"].get("topic"):
        raise ValueError("expected a topic-free candidate table")
    schedule = False
    if samples:
        if "mixture" in info["inputs"]:
            verify(folder / "mixture/mixture.npz", info["inputs"]["mixture"])
        for name in ("evidence.json", "errors.npz", "results.json"):
            verify(source / name, info["inputs"][name])
        verify(folder / "job.json", read_json(source / "evidence.json")["job_sha256"])
    else:
        for name in ("substitutions.json", "deltas.npz"):
            verify(source / name, info["inputs"][name])
        joint = root / "joint/joint.json"
        verify(joint, read_json(source / "substitutions.json")["joint_sha256"])
        layout = read_json(joint)
        verify(folder / "job.json", layout["job_sha256"])
        schedule = layout["width_first"]["schedule"]
        if type(schedule) is not bool:
            raise ValueError("missing schedule decision")
    verify(packet / "scores.npz", info["scores_sha256"])
    if "clues_sha256" in recipe:
        verify(packet / "clues.json", recipe["clues_sha256"])
    else:
        hashes["clues/clues.json"] = digest(packet / "clues.json")
    rows, chars, matrices = load_clues(packet)
    pred = read_json(root / "prediction.json")
    if set(pred) != {row["id"] for row in rows} or any(
        not isinstance(pred[row["id"]], str) or len(pred[row["id"]]) != len(row["slots"])
        for row in rows
    ):
        raise ValueError("mismatched predictions")
    return rows, chars, matrices, pred, schedule, samples, hashes


def prepare(rows, chars, matrices, pred, schedule, samples, vocab, review_limit=None):
    """Prepare held-out positions. Keep dates, short-message punctuation and unknowns frozen."""
    if review_limit is not None and (
        samples or not math.isfinite(review_limit) or not 0 < review_limit <= 100
    ):
        raise ValueError("an optional positive review limit up to 100 applies to point only")
    allowed = [
        i
        for i, c in enumerate(chars)
        if c in vocab and (chinese(c) or (schedule and c in PUNCTUATION))
    ]
    alphabet = "".join(chars[i] for i in allowed)
    lookup = {c: i for i, c in enumerate(alphabet)}
    texts = [pred[row["id"]] for row in rows]
    raw = "".join(texts)
    frozen = {i for m in FIELDS.finditer(raw) for i in range(*m.span())}
    seq = [vocab["[CLS]"]]
    active, locations, costs = [], [], []
    index = 0
    for j, (row, text, matrix) in enumerate(zip(rows, texts, matrices, strict=True)):
        for pos, c in enumerate(text):
            if c in lookup and c not in "【】" and index not in frozen:
                values = matrix[pos, allowed].copy()
                if review_limit is None:
                    eligible = set(row["slots"][pos]["chars"])
                    values[[char not in eligible for char in alphabet]] = np.inf
                else:
                    values[values > review_limit] = np.inf
                # A frozen prior reading may itself be outside the original candidate set.
                # It can compete as the null hypothesis, but must have a finite score.
                original = matrix[pos, allowed[lookup[c]]]
                if math.isfinite(original) and np.isfinite(values).any():
                    values[lookup[c]] = original
                    active.append(index)
                    locations.append(len(seq))
                    costs.append(values)
            seq.append(vocab.get(c.lower(), vocab["[UNK]"]))
            index += 1
        if j + 1 != len(rows) and len(text) < 32:
            seq.append(vocab["。" if schedule else "[SEP]"])
    seq.append(vocab["[SEP]"])
    return raw, alphabet, seq, locations, active, np.asarray(costs, dtype=np.float32)


def propose(model, vocab, prepared, *, schedule, samples):
    """Group nonadjacent positions in seven masks. Iterate over distributions, not edits."""
    import torch

    raw, alphabet, seq, locations, active, costs = prepared
    if not active:
        return []
    if len(seq) > model.config.max_position_embeddings:
        raise ValueError("same-image context exceeds the model's position limit")
    weights = torch.tensor([0.7, 1.0, 1.3])
    if samples:
        weights *= 2
    embedding = model.bert.embeddings.word_embeddings.weight
    tokens = torch.tensor([vocab[c] for c in alphabet])
    glyphs = embedding[tokens].float()
    mask = embedding[vocab["[MASK]"]].float()
    original = torch.tensor([alphabet.index(raw[i]) for i in active])
    observed = torch.tensor(costs)
    if schedule:
        observed = 3 * torch.log1p(observed / 3)
    penalty = weights[:, None, None] * observed
    penalty += torch.tensor([0.55 * (c in PUNCTUATION) for c in alphabet])
    count = len(active)
    stride = min(7, count)
    slots = torch.arange(count)
    at = torch.tensor(locations)
    current = embedding[seq].float().expand(len(weights), -1, -1).clone()
    history = []
    for step in range(6):
        groups = (slots + step) % stride
        inputs = current[:, None].expand(-1, stride, -1, -1).clone()
        inputs[:, groups, at] = mask
        hidden = model.bert(
            inputs_embeds=inputs.flatten(0, 1).to(embedding.dtype)
        ).last_hidden_state
        vectors = hidden.reshape(len(weights), stride, len(seq), -1)[:, groups, at]
        scores = model.cls(vectors)[:, :, tokens].float() - penalty
        best, choice = scores.max(-1)
        gain = best - scores[:, slots, original]
        if not torch.isfinite(gain).all():
            raise ValueError("non-finite candidate gain")
        posterior = (scores / (1.1 if step < 2 else 0.85)).softmax(-1)
        mix = posterior.amax(-1)[..., None].pow(0.48)
        current[:, at] = mix * (posterior @ glyphs) + (1 - mix) * mask
        history.append(
            [
                [
                    (i, alphabet[c], g)
                    for i, c, g in zip(active, letters, gains, strict=True)
                    if raw[i] != alphabet[c]
                ]
                for letters, gains in zip(choice.tolist(), gain.tolist(), strict=True)
            ]
        )
    return history


def phase_inputs(folder, hashes, rows, chars):
    """Accept only a phase table computed from precisely these single-image inputs."""
    info = read_json(folder / "clues.json")
    if info.get("mode") != "phase" or info.get("inputs", {}).get("source") != hashes:
        raise ValueError("phase table comes from different inputs")
    if info.get("scores_sha256") != digest(folder / "scores.npz"):
        raise ValueError("phase score hash mismatch")
    updated, alphabet, matrices = load_clues(folder)
    if (
        chars != alphabet
        or [(r["id"], len(r["slots"])) for r in updated]
        != [(r["id"], len(r["slots"])) for r in rows]
        or any(not np.isfinite(m).all() for m in matrices)
    ):
        raise ValueError("incompatible phase scores")
    return matrices


def one_pass(model, vocab, rows, chars, matrices, pred, schedule, samples, review_limit):
    import torch

    prepared = prepare(rows, chars, matrices, pred, schedule, samples, vocab, review_limit)
    with torch.inference_mode():
        history = propose(model, vocab, prepared, schedule=schedule, samples=samples)
    text, changes = consensus(history, prepared[0])
    text, changes, protected = protect_repetitions(rows, prepared[0], text, changes)
    result = {}
    start = 0
    for row, matrix in zip(rows, matrices, strict=True):
        stop = start + len(row["slots"])
        result[row["id"]] = text[start:stop]
        for item in changes + protected:
            if start <= item["index"] < stop:
                pos = item["index"] - start
                letter = item["after"]
                item.update(
                    id=row["id"],
                    position=pos + 1,
                    visual_cost=float(matrix[pos, chars.index(letter)]),
                    in_table=letter in row["slots"][pos]["chars"],
                )
        start = stop
    return result, dict(changes=changes, protected=protected, rounds=len(history))


def blend_phase(original, extra, weight):
    """Interpolate dense alignment scores before applying the original eligibility mask."""
    if isinstance(weight, bool) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("phase weight must lie in [0, 1]")
    if weight == 1:
        return extra
    if weight == 0:
        return original
    return [(1 - weight) * a + weight * b for a, b in zip(original, extra, strict=True)]


def review(
    folder,
    out,
    model_path,
    *,
    threads=4,
    bf16=False,
    review_limit=None,
    phase=None,
    phase_weight=None,
):
    if threads < 1:
        raise ValueError("threads must be positive")
    rows, chars, matrices, pred, schedule, samples, hashes = load_inputs(folder)
    extra = None
    if phase is None and phase_weight is not None:
        raise ValueError("--phase-weight requires --phase")
    if phase is not None:
        if not samples:
            raise ValueError("phase requires a samples run")
        if phase_weight is None:
            phase_weight = 1.0
        extra = blend_phase(matrices, phase_inputs(phase, hashes, rows, chars), phase_weight)
    vocab = read_vocab(model_path / "vocab.txt")
    model = load_model(model_path, threads)
    if model.config.vocab_size != len(vocab):
        raise ValueError("model vocabulary size mismatch")
    if bf16:
        model = model.bfloat16()
    import torch

    result, details = one_pass(
        model, vocab, rows, chars, matrices, pred, schedule, samples, review_limit
    )
    if extra is not None:
        # Keep the original eligibility gate. The broader phase shortlist is for readers.
        initial = dict(prediction=result, **details)
        result, details = one_pass(
            model, vocab, rows, chars, extra, result, schedule, samples, None
        )
        details.update(
            first_pass=initial,
            phase_weight=phase_weight,
            phase={name: digest(phase / name) for name in ("clues.json", "scores.npz")},
        )
    fresh(out)
    write_json(out / "prediction.json", result)
    write_json(
        out / "audit.json",
        dict(
            **details,
            inputs=hashes,
            review_limit=review_limit,
            bf16=bf16,
            model={
                f.name: digest(f)
                for f in sorted(model_path.iterdir())
                if f.suffix in {".json", ".txt", ".safetensors"}
            },
            torch_version=torch.__version__,
            schedule=schedule,
            samples=samples,
            prediction=digest(out / "prediction.json"),
        ),
    )
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bf16", action="store_true", help="opt in to bfloat16 CPU inference")
    p.add_argument("--review-limit", type=float, help="optional alternate point visual threshold")
    p.add_argument("--phase", type=Path, help="second samples pass with a point_phase table")
    p.add_argument(
        "--phase-weight", type=float, help="new cost share in second pass (0 to 1, default 1)"
    )
    args = p.parse_args(argv)
    review(
        args.folder,
        args.out,
        args.model,
        threads=args.threads,
        bf16=args.bf16,
        review_limit=args.review_limit,
        phase=args.phase,
        phase_weight=args.phase_weight,
    )


if __name__ == "__main__":
    main()
