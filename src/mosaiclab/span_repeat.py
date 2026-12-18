"""Use recurring same-image fragments as possible starts of longer repairs."""

from collections import defaultdict

import numpy as np


def seeds(pred, data):
    """Require two different source lines and no aggregate increase in prefix cost."""
    text = data["text"]
    if "".join(pred.values()) != text:
        raise ValueError("prediction and token input differ")
    owners = [key for key, row in pred.items() for _ in row]
    sources = defaultdict(set)
    for i, stop in enumerate(data["end"]):
        for n in range(2, min(stop - i, 4) + 1):
            word = text[i : i + n]
            if all("\u4e00" <= c <= "\u9fff" for c in word):
                sources[word].add(owners[i])
    common = [w for w, ids in sources.items() if len(ids) >= 2]
    index = {c: i for i, c in enumerate(data["alpha"])}
    for i, stop in enumerate(data["end"]):
        for word in common:
            others = sources[word] - {owners[i]}
            n = len(word)
            if i + n > stop or len(others) < 2:
                continue
            old = text[i : i + n]
            if any(c == d for c, d in zip(word, old, strict=True)):
                continue
            if change_cost(data, index, i, word) <= 0:
                yield i, word, sorted(others)


def change_cost(data, index, i, word):
    text = data["text"]
    matrix = data["M"]
    return float(
        sum(matrix[j, index[c]] - matrix[j, index[text[j]]] for j, c in enumerate(word, i))
    )


def expand(pred, data, vocab, generate):
    """Hold the copied phrase fixed while generating each neighboring completion."""
    index = {c: i for i, c in enumerate(data["alpha"])}
    text = data["text"]
    bag = {}
    for i, word, ids in seeds(pred, data):
        stop = i + len(word)
        variants = [word]
        if data["end"][i] > stop:
            alt = dict(
                data,
                text=text[:i] + word + text[stop:],
                seq=data["seq"].copy(),
                end=np.zeros_like(data["end"]),
            )
            alt["seq"][data["off"][i:stop]] = [vocab[c] for c in word]
            alt["end"][stop] = data["end"][i]
            for item in generate(alt):
                start = item["i"]
                if not stop <= start < start + len(item["new"]) <= min(stop + 6, data["end"][i]):
                    raise ValueError("completion outside seed line")
                variants.append(word + text[stop:start] + item["new"])
        for new in variants:
            cost = change_cost(data, index, i, new)
            if not np.isfinite(cost):
                raise ValueError("unmeasured repeated phrase")
            bag.setdefault(
                (i, new),
                dict(i=i, old=text[i : i + len(new)], new=new, cost=cost, seed=word, lines=ids),
            )
    return list(bag.values())


def choose(pred, trials, deltas, margin):
    """Compare all edits to the original; resolve close gains with visual evidence."""
    from .spans import compare

    # A longer edit can include a rare character. Score the whole fragment instead of
    # applying the shorter search's per-character probability floor.
    ranked = compare(pred, trials, deltas, margin=margin)
    groups = defaultdict(list)
    for row in ranked:
        row["required"] = max(row["required"], margin * row["count"])
        row["decision"] = "weak"
        if min(row["masked"], row["causal"]) >= max(1.0, margin) and row["gain"] >= row["required"]:
            row["decision"] = "alternative"
            groups[row["i"]].append(row)
    winners = []
    for rows in groups.values():
        best = max(c["gain"] for c in rows)
        close = [c for c in rows if best - c["gain"] <= margin]
        winner = min(close, key=lambda c: (c["cost"], -c["gain"], c["new"]))
        winner["ambiguous"] = len(close) > 1
        winners.append(winner)
    output = {k: list(v) for k, v in pred.items()}
    locks = set()
    for item in sorted(winners, key=lambda c: -c["gain"]):
        i = item["i"]
        stop = i + len(item["new"])
        if locks.intersection(range(i - 1, stop + 1)):
            item["decision"] = "nearby"
            continue
        locks.update(range(i, stop))
        j = item["position"] - 1
        output[item["id"]][j : j + len(item["new"])] = item["new"]
        item["decision"] = "apply"
    return {k: "".join(v) for k, v in output.items()}, ranked
