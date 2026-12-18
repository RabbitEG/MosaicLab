"""Decode measured character sets with an incremental language model, without a word list."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PathScore:
    text: str
    tokens: tuple[int, ...]
    language: float
    visual: float

    def total(self, weight):
        return self.language - weight * self.visual


class AlphabetTokens:
    """Only accept tokens whose complete decoded text belongs to the measured alphabet."""

    def __init__(self, chars, decoded, max_chars=6):
        if not chars or len(set(chars)) != len(chars):
            raise ValueError("expected a nonempty alphabet without duplicates")
        if type(max_chars) is not int or max_chars < 1:
            raise ValueError("invalid maximum token width")
        self.chars = chars
        self.decoded = tuple(decoded)
        index = {c: i for i, c in enumerate(chars)}
        groups = {}
        for token, word in enumerate(self.decoded):
            if not isinstance(word, str):
                raise ValueError("expected decoded token strings")
            if not 1 <= len(word) <= max_chars or any(c not in index for c in word):
                continue
            ids, letters = groups.setdefault(len(word), ([], []))
            ids.append(token)
            letters.append(tuple(index[c] for c in word))
        self.groups = {
            k: (np.asarray(ids), np.asarray(letters))
            for k, (ids, letters) in sorted(groups.items())
        }

    def available(self, cost, start):
        """Return legal token ids grouped by character length and their summed penalties."""
        for width, (tokens, columns) in self.groups.items():
            if start + width > len(cost):
                break
            penalty = cost[start + np.arange(width), columns].sum(axis=1)
            keep = np.isfinite(penalty)
            if keep.any():
                yield width, tokens[keep], penalty[keep]


def _prune(paths, width, weight):
    paths.sort(key=lambda p: (-p.total(weight), p.tokens))
    seen = set()
    out = []
    for path in paths:
        if path.text in seen:
            continue
        seen.add(path.text)
        out.append(path)
        if len(out) == width:
            break
    return out


def decode(cost, tokens, next_scores, *, beam=8, weight=1.0):
    """Search by character position. Positive infinity forbids a glyph at that position.

    next_scores receives a list of token-id tuples and the set of legal next
    ids as a one-dimensional array, and returns a (prefixes, ids) matrix of
    log probabilities normalized over the model's entire vocabulary.
    """
    cost = np.asarray(cost, dtype=float)
    if (
        cost.ndim != 2
        or cost.shape[1] != len(tokens.chars)
        or np.isnan(cost).any()
        or (cost < 0).any()
    ):
        raise ValueError("invalid visual penalties")
    if type(beam) is not int or beam < 1 or not math.isfinite(weight) or weight < 0:
        raise ValueError("invalid beam width or weight")
    if not len(cost) or not np.isfinite(cost).any(axis=1).all():
        return []
    buckets = [[] for _ in range(len(cost) + 1)]
    buckets[0].append(PathScore("", (), 0.0, 0.0))
    for start in range(len(cost)):
        prefixes = _prune(buckets[start], beam, weight)
        buckets[start] = []
        if not prefixes:
            continue
        groups = list(tokens.available(cost, start))
        if not groups:
            continue
        ids = np.concatenate([group[1] for group in groups])
        scores = np.asarray(next_scores([p.tokens for p in prefixes], ids), dtype=float)
        if (
            scores.shape != (len(prefixes), len(ids))
            or np.isnan(scores).any()
            or (scores > 0).any()
        ):
            raise ValueError("invalid next-token log probabilities")
        offset = 0
        for width, legal, penalties in groups:
            for prefix, lp in zip(prefixes, scores[:, offset : offset + len(legal)], strict=True):
                local = lp - weight * penalties
                # Keep beam completions per length, including paths that skip a position.
                count = 0
                seen = set()
                for j in np.argsort(-local, kind="stable"):
                    if not np.isfinite(local[j]):
                        break
                    token = int(legal[j])
                    word = tokens.decoded[token]
                    if word in seen:
                        continue
                    seen.add(word)
                    buckets[start + width].append(
                        PathScore(
                            prefix.text + word,
                            prefix.tokens + (token,),
                            prefix.language + float(lp[j]),
                            prefix.visual + float(penalties[j]),
                        )
                    )
                    count += 1
                    if count == beam:
                        break
            offset += len(legal)
    return _prune(buckets[-1], beam, weight)


def restricted_cost(row, chars, scores):
    """Use only the explicit per-slot character sets, even with zero image weight."""
    scores = np.asarray(scores, dtype=float)
    if (
        scores.shape != (len(row["slots"]), len(chars))
        or np.isnan(scores).any()
        or (scores < 0).any()
    ):
        raise ValueError("invalid visual scores")
    cost = np.full_like(scores, np.inf)
    ids = {c: i for i, c in enumerate(chars)}
    for i, slot in enumerate(row["slots"]):
        cols = [ids[c] for c in slot["chars"]]
        cost[i, cols] = scores[i, cols]
    return cost
