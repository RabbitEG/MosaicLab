"""Exhaustive k-best decoding over per-position character costs.

Language scores are first-order Markov scores, so retaining the best k prefixes
for each final character gives the exact top k for this particular model.
A result is a candidate, not a calibrated probability of the original text.
"""

import heapq
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def _validate_chars(chars: str) -> None:
    if not isinstance(chars, str) or not chars:
        raise ValueError("chars must be a nonempty string")
    if len(set(chars)) != len(chars):
        raise ValueError("chars must contain unique characters")


class BigramLM:
    """Smoothed character bigram language model trained on local text.

    Sentences are separate strings. Characters outside the supplied alphabet
    break a sequence, preventing accidental adjacency across unknown symbols.
    The start and end markers share a single sentinel state.
    """

    def __init__(self, chars: str, corpus: Iterable[str]):
        _validate_chars(chars)
        if isinstance(corpus, str):
            raise ValueError("corpus must be an iterable of sentences, not a string")
        self.chars = chars
        self._index = np.arange(len(chars) + 1, dtype=np.int32)
        self._table = np.zeros((len(chars) + 1, len(chars) + 1), dtype=np.int32)
        indices = {c: i for i, c in enumerate(chars)}
        sentinel = len(chars)
        for sentence in corpus:
            if not isinstance(sentence, str):
                raise ValueError("each corpus sentence must be a string")
            prev = sentinel
            for char in sentence:
                nxt = indices.get(char)
                if nxt is None:
                    if prev != sentinel:
                        self._table[prev, sentinel] += 1
                        prev = sentinel
                    continue
                self._table[prev, nxt] += 1
                prev = nxt
            if prev != sentinel:
                self._table[prev, sentinel] += 1
        self._freq = self._table.sum(axis=1, dtype=np.float64)
        self._smoothing = 25.0
        self._denom = float(self._freq.sum() + len(self._freq))

    @classmethod
    def from_legacy(cls, chars: str, path: Path) -> "BigramLM":
        """Load the sparse, pre-existing GB2312 transition count archive.

        The archive is supplied locally by the caller. It and its original
        corpus are not bundled with the package. The fixed smoothing and
        out-of-alphabet backoff match the experimental decoder.
        """
        _validate_chars(chars)
        obj = cls.__new__(cls)
        obj.chars = chars
        gb = "".join(
            bytes((hi, lo)).decode("gb2312", "ignore")
            for hi in range(176, 248)
            for lo in range(161, 255)
        )
        vocabulary = {c: i for i, c in enumerate(gb + "，。！、？：；（）…～")}
        obj._index = np.array([vocabulary.get(c, -2) for c in chars] + [-1], dtype=np.int32)
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {"x", "y", "v"}:
                raise ValueError("legacy archive must contain x, y, v")
            x, y, v = data["x"], data["y"], data["v"]
            if x.ndim != 1 or y.shape != x.shape or v.shape != x.shape:
                raise ValueError("legacy archive arrays must have equal 1-D shapes")
            if (
                np.any(x < 0)
                or np.any(x >= 6775)
                or np.any(y < 0)
                or np.any(y >= 6775)
                or np.any(v < 0)
            ):
                raise ValueError("invalid legacy transition data")
            obj._table = np.zeros((6775, 6775), dtype=np.int32)
            obj._table[x.astype(np.intp), y.astype(np.intp)] = v
        obj._freq = obj._table.sum(axis=1, dtype=np.float64)
        obj._smoothing = 25.0
        obj._denom = float(obj._freq.sum() + len(obj._freq))
        return obj

    def unigram(self) -> np.ndarray:
        """Return relative character frequencies aligned to this task's alphabet."""
        indices = self._index[:-1]
        values = np.where(indices == -2, 1.0, self._freq[indices] + 1.0)
        return values / values.sum()

    def rarity(self) -> np.ndarray:
        """Capped log-frequency shortfall for Han characters, in alphabet order."""
        freq = self.unigram()
        han = np.array(["\u4e00" <= c <= "\u9fff" for c in self.chars])
        costs = np.zeros_like(freq)
        if han.any():
            values = freq[han]
            costs[han] = np.log(values.mean() / values).clip(0, 8)
        return costs

    def transition(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Return log scores for candidate-index arrays, with -1 as sentinel."""
        x, y = self._index[left], self._index[right]
        count = self._table[x[:, None], y[None, :]]
        count = np.where((x[:, None] == -2) | (y[None, :] == -2), 0.0, count)
        prior = np.where(y == -2, 1.0 / 20000, (self._freq[y] + 1) / self._denom)
        freq = np.where(x == -2, 0, self._freq[x])
        return np.log((count + self._smoothing * prior) / (freq[:, None] + self._smoothing))


def _pixel_only(lists, penalties, chars, k):
    """Enumerate top sums via a heap without constructing Cartesian products."""
    permutations = [np.argsort(p, kind="stable") for p in penalties]
    candidates = [ids[p] for ids, p in zip(lists, permutations)]
    costs = [p[o] for p, o in zip(penalties, permutations)]
    initial = (0,) * len(lists)
    heap = [(sum(row[0] for row in costs), initial)]
    seen = {initial}
    results = []
    while heap and len(results) < k:
        cost, indices = heapq.heappop(heap)
        text = "".join(chars[candidates[i][p]] for i, p in enumerate(indices))
        results.append({"text": text, "score": -float(cost)})
        for pos in range(len(indices)):
            nxt = list(indices)
            nxt[pos] += 1
            nxt = tuple(nxt)
            if nxt[pos] < len(costs[pos]) and nxt not in seen:
                seen.add(nxt)
                next_cost = cost - costs[pos][indices[pos]] + costs[pos][nxt[pos]]
                heapq.heappush(heap, (next_cost, nxt))
    return results


def search(
    errors: np.ndarray,
    chars: str,
    *,
    limit: float,
    scale: float,
    k: int = 3,
    lm: BigramLM | None = None,
) -> list[dict]:
    """Return top scoring strings after applying a per-character hard limit.

    Scores sum ``-0.5 * (error / scale)**2`` and, if an LM is supplied, its
    smoothed start, bigram and end log scores. ``limit`` is inclusive. Positive
    infinity denotes an invalid character. An empty lattice returns no paths.
    """
    _validate_chars(chars)
    arr = np.asarray(errors, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != len(chars) or arr.shape[0] == 0:
        raise ValueError("errors must have shape (nonzero positions, len(chars))")
    if np.isnan(arr).any() or (arr < 0).any():
        raise ValueError("errors must be nonnegative and cannot contain NaN")
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("limit must be finite and nonnegative")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if lm is not None and lm.chars != chars:
        raise ValueError("LM alphabet must match chars exactly")
    lists = [np.flatnonzero(np.isfinite(row) & (row <= limit)) for row in arr]
    if any(len(ids) == 0 for ids in lists):
        return []
    penalties = [0.5 * (row[ids] / scale) ** 2 for row, ids in zip(arr, lists)]
    if lm is None:
        return _pixel_only(lists, penalties, chars, k)

    prev = np.array([-1], dtype=np.intp)
    scores = np.zeros((1, 1), dtype=float)
    history = []
    # Batching avoids a complete alphabet-by-alphabet-by-k allocation.
    for ids, cost in zip(lists, penalties):
        blocks = []
        for start in range(0, len(ids), 64):
            part = ids[start : start + 64]
            values = scores[None, :, :] + lm.transition(prev, part).T[:, :, None]
            values = values.reshape(len(part), -1)
            take = min(k, values.shape[1])
            order = np.argsort(-values, axis=1, kind="stable")[:, :take]
            blocks.append((np.take_along_axis(values, order, axis=1), order))
        scores = np.concatenate([v for v, _ in blocks]) - cost[:, None]
        history.append(np.concatenate([v for _, v in blocks]))
        prev = ids
    final = (scores + lm.transition(prev, np.array([-1]))).ravel()
    outputs = []
    for q in np.argsort(-final, kind="stable")[:k]:
        q = int(q)
        if not np.isfinite(final[q]):
            continue
        score = float(final[q])
        sequence = []
        for ids, back in zip(reversed(lists), reversed(history)):
            sequence.append(chars[ids[q // back.shape[1]]])
            q = int(back.flat[q])
        outputs.append({"text": "".join(reversed(sequence)), "score": score})
    return outputs
