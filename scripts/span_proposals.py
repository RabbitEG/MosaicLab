"""Generate measured local edits by filling contiguous masks with a local BERT model."""

import math

import numpy as np


def _validate(data, vocab, width, max_span):
    if type(width) is not int or width < 1 or type(max_span) is not int or max_span < 1:
        raise ValueError("width and max_span must be positive integers")
    text, alpha = data["text"], data["alpha"]
    if (
        not isinstance(text, str)
        or not isinstance(alpha, str)
        or not alpha
        or len(set(alpha)) != len(alpha)
    ):
        raise ValueError("expected text and a unique nonempty alphabet")
    if any(c not in vocab for c in ("[CLS]", "[SEP]", "[MASK]")):
        raise ValueError("missing special vocabulary tokens")
    seq, off, end, token = [np.asarray(data[k]) for k in ("seq", "off", "end", "token")]
    matrix = np.asarray(data["M"], dtype=float)
    if any(a.ndim != 1 or a.dtype.kind not in "iu" for a in (seq, off, end, token)):
        raise ValueError("sequence, offsets, end and token arrays must be integer vectors")
    if off.shape != (len(text),) or end.shape != (len(text),) or token.shape != (len(alpha),):
        raise ValueError("inconsistent text or alphabet sizes")
    if (
        matrix.shape != (len(text), len(alpha))
        or np.isnan(matrix).any()
        or np.isneginf(matrix).any()
    ):
        raise ValueError("invalid cost matrix")
    weights = data["weights"]
    if not weights or any(
        isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0
        for w in weights
    ):
        raise ValueError("weights must be positive and finite")
    if len(set(weights)) != len(weights):
        raise ValueError("weights must be distinct")
    if len(off) and (off.min() < 0 or off.max() >= len(seq) or np.any(np.diff(off) <= 0)):
        raise ValueError("offsets must increase within the token sequence")
    if np.any(seq < 0) or np.any(token < 0):
        raise ValueError("token IDs must be nonnegative")
    index = {c: i for i, c in enumerate(alpha)}
    for i, stop in enumerate(end):
        if stop == 0:
            continue
        if (
            not i < stop <= len(text)
            or text[i] not in index
            or not np.isfinite(matrix[i, index[text[i]]])
        ):
            raise ValueError("invalid eligible span start")
        if np.any(np.diff(off[i:stop]) != 1):
            raise ValueError("eligible span crosses a separator")
        if any(
            text[j] not in index or not np.isfinite(matrix[j, index[text[j]]])
            for j in range(i, stop)
        ):
            raise ValueError("eligible span has an unsupported baseline")
    return text, alpha, seq, off, end, token, matrix, weights, index


def _search(data, vocab, width, max_span, score_batch):
    text, alpha, seq, off, end, token, matrix, weights, index = _validate(
        data, vocab, width, max_span
    )
    spans = [(i, n) for i in range(len(text)) for n in range(1, min(max_span, end[i] - i) + 1)]
    paths = [(span, (-1,) * span[1], 0.0, 0.0) for span in spans]
    bag = {}
    for step in range(max_span):
        next_paths = {}
        for batch_start in range(0, len(paths), 48):
            batch = paths[batch_start : batch_start + 48]
            logits, owners, positions = score_batch(batch, seq, off, token, vocab)
            cursor = 0
            for owner, ((i, n), word, cost, scale) in enumerate(batch):
                pending = [j for j, c in enumerate(word) if c < 0]
                count = len(pending)
                if owners[cursor : cursor + count] != [owner] * count:
                    raise ValueError("scorer returned incorrect mask ownership")
                base = logits[cursor : cursor + count]
                loc = positions[cursor : cursor + count]
                cursor += count
                for sc in weights if not step else [scale]:
                    scores = base - sc * matrix[loc]
                    best = scores.max(1)
                    if not np.isfinite(best).all():
                        raise ValueError("a masked position has no eligible candidate")
                    normalizer = np.log(np.exp(scores - best[:, None]).sum(1))
                    slot = normalizer.argmin()
                    j, vals = pending[slot], scores[slot]
                    for u in np.argsort(-vals, kind="stable")[:width]:
                        if not np.isfinite(vals[u]):
                            continue
                        candidate = word[:j] + (int(u),) + word[j + 1 :]
                        weight = float(cost + vals[u] - best[slot] - normalizer[slot])
                        next_paths.setdefault((i, n, sc), []).append((weight, candidate))
        paths = []
        for (i, n, sc), candidates in next_paths.items():
            for rank, (weight, word) in enumerate(sorted(candidates, reverse=True)[:width]):
                if -1 in word:
                    paths.append(((i, n), word, weight, sc))
                    continue
                new = "".join(alpha[u] for u in word)
                start = i
                while new and new[0] == text[start]:
                    start += 1
                    new = new[1:]
                while new and new[-1] == text[start + len(new) - 1]:
                    new = new[:-1]
                if not new:
                    continue
                if (start, new) not in bag:
                    diff = [
                        matrix[j, index[c]] - matrix[j, index[text[j]]]
                        for j, c in enumerate(new, start)
                    ]
                    bag[start, new] = dict(
                        i=start,
                        new=new,
                        old=text[start : start + len(new)],
                        cost=float(sum(diff)),
                        maxbad=float(max(diff)),
                        source=[],
                    )
                bag[start, new]["source"].append((n, rank, sc, round(weight, 3)))
        if not paths:
            break
    return list(bag.values())


def propose(model, vocab, data, *, width=3, max_span=5):
    """Return edits with a list of search sources for each distinct position and text.

    The caller provides line separators and per-position limits. Candidate costs
    must correspond to ``alpha`` and be finite for each eligible baseline glyph.
    All positions in a span share the same contiguous substring of ``seq``.
    """
    import torch

    def score_batch(paths, seq, offsets, token, vocabulary):
        queries, owners, mask_positions, text_positions = [], [], [], []
        for owner, ((i, n), word, _, _) in enumerate(paths):
            left, right = max(0, offsets[i] - 14), min(len(seq), offsets[i] + n + 14)
            query = [vocabulary["[CLS]"], *seq[left:right], vocabulary["[SEP]"]]
            pos = offsets[i] - left + 1
            for j, value in enumerate(word):
                query[pos + j] = vocabulary["[MASK]"] if value < 0 else token[value]
                if value < 0:
                    owners.append(owner)
                    mask_positions.append(pos + j)
                    text_positions.append(i + j)
            queries.append(query)
        lengths = [len(query) for query in queries]
        ids = torch.zeros((len(queries), max(lengths)), dtype=torch.long)
        for j, query in enumerate(queries):
            ids[j, : len(query)] = torch.tensor(query)
        attention = torch.arange(ids.shape[1])[None, :] < torch.tensor(lengths)[:, None]
        hidden = model.bert(ids, attention_mask=attention.long()).last_hidden_state[
            owners, mask_positions
        ]
        logits = model.cls(hidden).float()[:, torch.tensor(token)].numpy()
        return logits, owners, text_positions

    with torch.inference_mode():
        return _search(data, vocab, width, max_span, score_batch)
