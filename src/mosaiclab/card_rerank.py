"""Score admissible edits from independent readings of the same candidate table."""

import math
import warnings
from pathlib import Path

from .card_vote import combine, inputs
from .layout_review import FIELDS
from .workflow import digest, fresh, write_json


def possible(card, text):
    """Report each compatible path separately, keeping visual scores in slot order."""
    for path in card["paths"]:
        slots = path["slots"]
        if len(text) == len(slots) and all(c in a for c, (a, _) in zip(text, slots, strict=True)):
            costs = [v[a.index(c)] for c, (a, v) in zip(text, slots, strict=True)]
            yield path["path"], path["cost"], costs


def generate(card, proposals):
    """Try a full proposal and its local edits. Never join incompatible paths."""
    old = card["base"]
    consensus = combine(card, proposals)["selected"]
    if not any(possible(card, old)):
        return [old]
    locked = {i for f in FIELDS.finditer(old) for i in range(*f.span())}
    offer = {old}
    for text in [*proposals, consensus]:
        for path in card["paths"]:
            new = "".join(
                c if c in chars and i not in locked else old[i]
                for i, (c, (chars, _)) in enumerate(zip(text, path["slots"], strict=True))
            )
            changes = [i for i, c in enumerate(new) if c != old[i]]
            if not changes:
                continue
            groups = []
            for i in changes:
                if not groups or i > groups[-1][-1] + 2:
                    groups.append([])
                groups[-1].append(i)
            for group in [*groups, changes]:
                left, right = group[0], group[-1] + 1
                candidate = old[:left] + new[left:right] + old[right:]
                if candidate not in offer and any(possible(card, candidate)):
                    offer.add(candidate)
    return [old] + sorted(offer - {old})


def describe(card, proposals, text):
    """Anchor every comparison to the earliest path compatible with the original."""
    baseline = next(possible(card, card["base"]), None)
    if baseline is None:
        return None
    for path, prior, values in possible(card, text):
        if path != baseline[0]:
            continue
        visual = sum(3 * math.log1p(v / 3) for v in values)
        votes = sum(proposal[i] == c for i, c in enumerate(text) for proposal in proposals)
        return dict(text=text, path=path, prior=prior, visual=visual, votes=votes)
    return None


def rank(items, scores, margin=4.0, *, guard_edits=False):
    if not items or len(items) != len(scores) or not all(math.isfinite(x) for x in scores):
        raise ValueError("invalid local model scores")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    base = items[0]
    if any(item["path"] != base["path"] or item["prior"] != base["prior"] for item in items):
        raise ValueError("relative scores must share a layout")
    results = []
    for item, value in zip(items, scores, strict=True):
        delta = float(value - scores[0])
        gain = delta + 2 * (item["votes"] - base["votes"]) - (item["visual"] - base["visual"])
        if not math.isfinite(gain):
            raise ValueError("non-finite gain")
        results.append(dict(**item, language_delta=delta, gain=gain))
    winner = max(results, key=lambda x: x["gain"])
    if guard_edits and winner is not results[0]:
        # Every edited position needs evidence and close competitors count against a rewrite.
        changes = sum(a != b for a, b in zip(winner["text"], base["text"], strict=True))
        runner = max(item["gain"] for item in results if item is not winner)
        gap = winner["gain"] - runner
        winner.update(changes=changes, runner_gap=gap)
        if winner["gain"] < margin * changes or gap < margin or gap == 0:
            return base["text"], results
    return (winner if winner["gain"] >= margin else base)["text"], results


def run(folder, files, out, score_batches, *, margin=4.0, guard_edits=False):
    """Compare three reviewers with the same starting text and one frozen image context."""
    folder, out = Path(folder), Path(out)
    files = [Path(f) for f in files]
    if len(files) != 3:
        raise ValueError("reranking expects three replies")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    cards, replies = inputs(folder, files)
    rows = {}
    batches = []
    history = ""
    for key, card in cards.items():
        original = card["base"]
        proposals = [v[key] for v in replies]
        texts = generate(card, proposals)
        items = []
        if len(texts) > 1:
            items = [
                item for text in texts if (item := describe(card, proposals, text)) is not None
            ]
            if len(items) > 1:
                batches.append(([item["text"] + "\n" for item in items], history[-90:]))
            else:
                items = []
        rows[key] = dict(original=original, items=items)
        if not any(possible(card, original)):
            rows[key]["skipped"] = "baseline_outside_paths"
            warnings.warn(
                f"row {key!r}: baseline is outside the available candidates, keeping it unchanged",
                stacklevel=2,
            )
        history += original + ("\n" if len(original) < 32 else "")
    scores, model = score_batches(batches) if batches else ([], None)
    if len(scores) != len(batches):
        raise ValueError("missing or surplus score batches")
    iterator = iter(scores)
    pred = {}
    for key, row in rows.items():
        selected = row["original"]
        if row["items"]:
            selected, row["items"] = rank(
                row["items"], next(iterator), margin, guard_edits=guard_edits
            )
        row["selected"] = pred[key] = selected
    fresh(out)
    write_json(out / "prediction.json", pred)
    write_json(
        out / "review.json",
        dict(
            cards_sha256=digest(folder / "cards.json"),
            reply_sha256=[digest(f) for f in files],
            lines=rows,
            margin=margin,
            guard_edits=guard_edits,
            model=model,
            prediction_sha256=digest(out / "prediction.json"),
        ),
    )
    return pred
