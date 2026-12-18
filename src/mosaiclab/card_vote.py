"""Check review replies and combine majority edits that fit a single measured path."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .workflow import digest, fresh, read_json, write_json


def read_reply(path, bases):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate reply key")
        return result

    reply = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(reply, dict) or set(reply) != set(bases):
        raise ValueError("expected exactly one reply for every row")
    for key, text in reply.items():
        if not isinstance(text, str) or len(text) != len(bases[key]):
            raise ValueError(f"wrong length for row {key}")
    return reply


def combine(card, texts):
    """Prefer a compatible majority, falling back to the baseline on ambiguous ties."""
    original = card["base"]
    if (
        not texts
        or not original
        or any(not isinstance(text, str) or len(text) != len(original) for text in texts)
    ):
        raise ValueError("expected one or more equal-length readings")
    majority = {}
    for i, group in enumerate(zip(*texts, strict=True)):
        char, count = Counter(group).most_common(1)[0]
        if count * 2 > len(group) and char != original[i]:
            majority[i] = (char, count)
    alternatives = []
    support = [[] for _ in texts]
    for path in card["paths"]:
        slots = [slot[0] for slot in path["slots"]]
        if len(slots) != len(original):
            raise ValueError("slot count differs from prediction")
        for ranks, text in zip(support, texts, strict=True):
            if all(c in allowed for c, allowed in zip(text, slots, strict=True)):
                ranks.append(path["path"])
        selected = list(original)
        kept = []
        for i, (char, count) in majority.items():
            if char in slots[i]:
                selected[i] = char
                kept.append(dict(position=i + 1, char=char, votes=count))
        if kept and all(c in slots[i] for i, c in enumerate(selected)):
            alternatives.append(
                dict(
                    text="".join(selected),
                    path=path["path"],
                    edits=kept,
                    votes=sum(edit["votes"] for edit in kept),
                )
            )
    best = max((alt["votes"] for alt in alternatives), default=0)
    winners = [alt for alt in alternatives if alt["votes"] == best]
    if not majority:
        reason = "no_majority_changes"
    elif not winners:
        reason = "no_compatible_path"
    elif len({a["text"] for a in winners}) > 1:
        reason = "competing_layouts"
    else:
        reason = "accepted"
    selected = winners[0]["text"] if reason == "accepted" else original
    return dict(
        original=original,
        selected=selected,
        reason=reason,
        reply_paths=support,
        majority=[dict(position=i + 1, char=c, votes=n) for i, (c, n) in majority.items()],
        alternatives=alternatives,
    )


def inputs(folder, files):
    folder = Path(folder)
    files = [Path(path) for path in files]
    if not files or len(set(path.resolve() for path in files)) != len(files):
        raise ValueError("supply distinct reply files")
    audit = read_json(folder / "audit.json")
    if audit.get("hide_text"):
        raise ValueError("use the original unmasked card set for scoring")
    for name in ("cards.json", "prediction.json"):
        if digest(folder / name) != audit["outputs"][name]:
            raise ValueError(f"{name} differs from exported cards")
    cards = read_json(folder / "cards.json")
    original = read_json(folder / "prediction.json")
    if not cards or {key: card["base"] for key, card in cards.items()} != original:
        raise ValueError("use the original unmasked card set for scoring")
    replies = [read_reply(path, original) for path in files]
    return cards, replies


def review(folder, files, out):
    folder, out = Path(folder), Path(out)
    files = [Path(path) for path in files]
    cards, replies = inputs(folder, files)
    records = {key: combine(card, [reply[key] for reply in replies]) for key, card in cards.items()}
    result = {key: r["selected"] for key, r in records.items()}
    fresh(out)
    write_json(out / "prediction.json", result)
    write_json(
        out / "votes.json",
        dict(
            cards_sha256=digest(folder / "cards.json"),
            reply_sha256=[digest(path) for path in files],
            lines=records,
            prediction_sha256=digest(out / "prediction.json"),
        ),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reply", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review(args.folder, args.reply, args.out)


if __name__ == "__main__":
    main()
