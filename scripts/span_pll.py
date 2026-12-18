"""Compute local masked-token log likelihoods around proposed text spans."""

import numpy as np


def queries(vocab, data, items):
    """Deduplicate masked contexts and describe requested token probabilities.

    Sequence offsets point into a sequence that may have separators between
    lines. A candidate may only cover consecutive sequence positions.
    """
    text = data["text"]
    seq = np.asarray(data["seq"])
    off = np.asarray(data["off"])
    if not isinstance(text, str) or not text:
        raise ValueError("text must be a nonempty string")
    if seq.ndim != 1 or seq.dtype.kind not in "iu" or not len(seq) or (seq < 0).any():
        raise ValueError("seq must contain nonnegative token IDs")
    if (
        off.ndim != 1
        or off.dtype.kind not in "iu"
        or len(off) != len(text)
        or (off < 0).any()
        or (off >= len(seq)).any()
        or (np.diff(off) <= 0).any()
    ):
        raise ValueError("offsets must be strictly increasing and match the text")
    if not all(
        k in vocab and type(vocab[k]) is int and vocab[k] >= 0 for k in ("[CLS]", "[SEP]", "[MASK]")
    ):
        raise ValueError("missing special token IDs")
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError("items must be a nonempty sequence")
    keys = {}
    wanted = []
    jobs = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each candidate must be an object")
        i, old, new = item.get("i"), item.get("old"), item.get("new")
        if (
            type(i) is not int
            or not isinstance(old, str)
            or not isinstance(new, str)
            or not 1 <= len(new) <= 10
            or len(old) != len(new)
            or i < 0
            or i + len(new) > len(text)
            or text[i : i + len(new)] != old
        ):
            raise ValueError("candidate does not match the text")
        if any(c not in vocab or type(vocab[c]) is not int or vocab[c] < 0 for c in new):
            raise ValueError("candidate character is missing from vocabulary")
        n = len(new)
        if np.any(np.diff(off[i : i + n]) != 1):
            raise ValueError("candidate crosses a sequence separator")
        entries = []
        for j in range(max(0, i - 3), min(len(text), i + n + 3)):
            site = int(off[j])
            left, right = max(0, site - 15), min(len(seq), site + 16)
            orig = np.array([vocab["[CLS]"], *seq[left:right], vocab["[SEP]"]], dtype=np.int64)
            alternate = orig.copy()
            pos = int(off[i]) - left + 1
            # Candidate is within radius 15, including the 3 neighbor positions.
            if pos < 1 or pos + n > len(orig) - 1:
                raise ValueError("candidate falls outside the context window")
            alternate[pos : pos + n] = [vocab[c] for c in new]
            mask_pos = site - left + 1
            pair = []
            for row in (orig, alternate):
                target = int(row[mask_pos])
                row[mask_pos] = vocab["[MASK]"]
                key = (tuple(row.tolist()), mask_pos)
                if key not in keys:
                    keys[key] = len(keys)
                    wanted.append(set())
                query_id = keys[key]
                wanted[query_id].add(target)
                pair.append((query_id, target))
            entries.append((j - i, pair[0], pair[1]))
        jobs.append(entries)
    return list(keys), wanted, jobs


def assemble(jobs, values):
    """Return candidate order with half-precision rounding used by the prototype."""
    return [
        [
            [int(pos), float(np.float16(values[a])), float(np.float16(values[b]))]
            for pos, a, b in job
        ]
        for job in jobs
    ]


def score(model, vocab, data, items):
    """Score each edit and its three neighboring characters with a local BERT model."""
    import torch

    lookup, wanted, jobs = queries(vocab, data, items)
    values = {}
    with torch.inference_mode():
        for start in range(0, len(lookup), 64):
            batch = lookup[start : start + 64]
            lengths = torch.tensor([len(seq) for seq, _ in batch])
            ids = torch.zeros((len(batch), int(lengths.max())), dtype=torch.long)
            for j, (seq, _) in enumerate(batch):
                ids[j, : len(seq)] = torch.tensor(seq)
            mask = (torch.arange(ids.shape[1])[None, :] < lengths[:, None]).long()
            hidden = model.bert(ids, attention_mask=mask).last_hidden_state
            hidden = hidden[torch.arange(len(batch)), [pos for _, pos in batch]]
            probabilities = model.cls(hidden).float().log_softmax(-1)
            batch_rows, token_ids = [], []
            for j in range(len(batch)):
                for token in sorted(wanted[start + j]):
                    batch_rows.append(j)
                    token_ids.append(token)
            if max(token_ids) >= probabilities.shape[-1]:
                raise ValueError("token ID exceeds model vocabulary")
            selected = probabilities[batch_rows, token_ids].half().cpu().tolist()
            values.update(
                {
                    (start + j, token): float(value)
                    for j, token, value in zip(batch_rows, token_ids, selected, strict=True)
                }
            )
    return assemble(jobs, values)
