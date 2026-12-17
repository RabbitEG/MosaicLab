"""Visual overlap and candidate phrase-sharing weights, without model dependencies."""

import numpy as np


def visual_overlap(costs):
    """Return pairwise log overlap of nonnegative per-character visual costs."""
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 2 or np.isnan(costs).any() or (costs < 0).any():
        raise ValueError("costs must be a two-dimensional nonnegative matrix")
    weights = np.exp(-0.8 * costs)
    weights /= weights.sum(axis=1, keepdims=True).clip(0.001)
    return np.log((weights @ weights.T * costs.shape[1]).clip(1e-12))


def phrase_weights(similarity, text, charset):
    """Return symmetric phrase-sharing weights and text-free match metadata.

    Match positions are one-based; the function never returns phrase contents.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    similarity = np.asarray(similarity, dtype=np.float64)
    n = len(text)
    if similarity.shape != (n, n) or not np.isfinite(similarity).all():
        raise ValueError("similarity must be a finite square matrix matching text")
    chars = list(charset)
    if any(not isinstance(char, str) or len(char) != 1 for char in chars):
        raise ValueError("charset must contain single characters")
    ids = {char: i for i, char in enumerate(chars)}
    indices = np.array([ids.get(char, -1) for char in text], dtype=int)
    ok = indices >= 0
    equal = (indices[:, None] == indices[None, :]) & ok[:, None]
    scores = np.clip(similarity, -3.0, 4.5) - 0.6 + equal * 1.2
    scores[~ok, :] = -50
    scores[:, ~ok] = -50
    weights = np.zeros((n, n), dtype=np.float32)
    matches = []
    for gap in range(3, n - 2):
        seq = np.diag(scores, gap)
        score = best = 0.0
        for i, value in enumerate(np.r_[seq, -1e6]):
            if not score:
                start = i
            score = max(0.0, score + value)
            if score > best:
                best, end = score, i + 1
            if score == 0 and best:
                length = end - start
                if 3 <= length <= gap and best >= 7.5:
                    matches.append(
                        dict(
                            left=start + 1,
                            right=start + gap + 1,
                            length=length,
                            score=float(round(best, 2)),
                        )
                    )
                    for j in range(max(0, start - 1), min(end + 1, len(seq))):
                        weight = min((best - 6.5) * 0.3, 0.95) if start <= j < end else 0.15
                        if ok[j] and ok[j + gap]:
                            weights[j, j + gap] = weight
                            weights[j + gap, j] = weight
                best = 0.0
    return weights, matches
