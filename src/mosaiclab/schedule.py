"""Sparse point decoding with optional Chinese date and clock fields.

Each edge consumes either a full-width character or a whole field. Only fields
with identical glyph advances share a likelihood. Free text is resolved by
the bigram model after choosing the layout. No reference transcript is used.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .width_first import _ownership


@dataclass(frozen=True)
class Field:
    kind: str
    words: tuple[str, ...]
    cost: float
    advances: np.ndarray
    indices: np.ndarray


def vocabulary():
    """Priors are experimental code lengths in natural-log units."""
    yield "year", [f"{v}年" for v in range(1990, 2050)], 4.2
    yield "month", [f"{v}月" for v in range(1, 13)], 4.0
    yield "date", [f"{v}日" for v in range(1, 32)], 4.4
    yield "day", [str(v) for v in range(1, 32)], 5.5
    yield "weekday", [f"（周{d}）" for d in "一二三四五六日天"], 5.8
    yield "clock", [f"{h}:{m:02d}" for h in range(24) for m in range(0, 60, 15)], 4.7
    yield "minute", [f"{h}:{m:02d}" for h in range(24) for m in range(60)], 7.0
    yield "hyphen", ["-"], 4.0
    yield "dash", ["–"], 4.0
    yield "list", ["、"], 4.0
    yield "number", list("0123456789"), 3.8
    yield "index", [f"{i}、" for i in range(1, 21)], 3.5
    yield "punct", list("。，、；：！？【】（）"), 3.8


def compile_fields(proj):
    by_char = {c: i for i, c in enumerate(proj.bank.chars) if proj.valid[i]}
    fields = []
    for kind, choices, base in vocabulary():
        groups = {}
        for word in choices:
            if not all(c in by_char for c in word):
                continue
            advances = tuple(float(proj.widths[by_char[c]]) for c in word)
            groups.setdefault(advances, []).append(word)
        for widths, words in groups.items():
            indices = np.asarray([[by_char[c] for c in word] for word in words])
            fields.append(Field(kind, tuple(words), base, np.r_[0, np.cumsum(widths)], indices))
    return fields


_SEPARATORS = ("list", "hyphen", "dash")
_TIMES = ("year", "month", "date", "day", "clock")


def field_prior(previous, kind, default):
    if previous in ("number", "date", "day", "clock", "weekday") and kind in _SEPARATORS:
        return 0.95
    if previous in _SEPARATORS and kind in _TIMES:
        return 1.35
    if previous == "year" and kind == "number":
        return 1.6
    if previous == "weekday" and kind == "clock":
        return 0.3
    if previous == "month" and kind in ("number", "day"):
        return 1.5
    if previous == "weekday" and kind == "date":
        return 9.0
    if (previous, kind) in (
        ("year", "month"),
        ("month", "date"),
        ("date", "weekday"),
        ("number", "number"),
    ):
        return 0.7
    if kind == "index":
        return 1.5
    if kind == "number" and previous == "begin":
        return 3.0
    return default


class ScheduleSearch:
    """A finite beam over text positions and fractional pen starts."""

    def __init__(self, engine, fields):
        self.engine = engine
        self.proj, self.cfg = engine.proj, engine.cfg
        self.fields = fields
        self.full = engine.tags.index("C")
        self.han = engine.members[self.full]
        self.compact = np.unique(np.concatenate([f.indices.ravel() for f in fields]))
        index = np.zeros(len(self.proj.bank.chars), dtype=int)
        index[self.compact] = np.arange(len(self.compact))
        self.ids = [index[f.indices] for f in fields]
        self.low = float(self.proj.widths[self.compact].min())
        self.high = max(float(self.proj.widths[self.compact].max()), self.cfg.advance)
        self.field_cost = lru_cache(maxsize=4096)(self._field_cost)
        self.small_loss = lru_cache(maxsize=4096)(self._small_loss)
        self.han_cost = lru_cache(maxsize=4096)(self._han_cost)

    def close(self):
        for cache in (self.field_cost, self.small_loss, self.han_cost):
            cache.cache_clear()

    def _loss(self, pen, stop, ids):
        p = self.proj
        mask = _ownership(pen, stop, p.period, self.cfg.phases, p.cols)
        if not mask.any():
            return np.zeros(len(ids))
        col, phase = divmod(pen, p.period)
        start = col + p.pad
        diff = p.project(phase)[ids][:, mask] - p.obs[start : start + p.cols][mask]
        loss = np.square(diff) / (2 * self.engine.options.field_sigma**2)
        return np.minimum(loss, self.engine.options.field_cap).sum(axis=(1, 2))

    def _small_loss(self, pen, stop):
        return self._loss(pen, stop, self.compact)

    def _han_cost(self, pen, stop):
        prior = self.engine.log_prior[self.han]
        terms = prior - self._loss(pen, stop, self.han)
        return -float(np.logaddexp.reduce(terms))

    def _field_cost(self, index, ticks):
        field = self.fields[index]
        ids = self.ids[index]
        losses = np.zeros(len(ids))
        for j, (a, b) in enumerate(zip(ticks, ticks[1:])):
            losses += self.small_loss(a, b)[ids[:, j]]
        score = math.log(len(ids)) - float(np.logaddexp.reduce(-losses))
        return score, field.words[int(losses.argmin())]

    def search(self, start, end, count):
        cfg, opts = self.cfg, self.engine.options
        states = [{} for _ in range(count + 1)]

        def tick(x):
            return math.floor(x * cfg.phases + 0.5)

        def feasible(i, x):
            return (
                x + (count - i) * self.high >= end - cfg.slack * cfg.size
                and x + (count - i) * self.low <= end + cfg.size * 0.62
            )

        def push(i, cost, x, kind, path):
            if not feasible(i, x):
                return
            if i == count:
                error = abs(x - end + 1.0)
                if opts.half_end and kind in ("punct", "weekday"):
                    error = min(error, abs(x - end - 0.5 * cfg.advance))
                cost += (error / max(0.5, cfg.width_sigma * cfg.size)) ** 2
            key = tick(x), kind
            if key not in states[i] or cost < states[i][key][0]:
                states[i][key] = (cost, x, kind, path)

        push(0, 0.0, start, "begin", ())
        for i in range(count):
            keep = sorted(states[i].values(), key=lambda v: v[0] - cfg.progress * v[1])[: cfg.beam]
            states[i].clear()
            for cost, x, prev, path in keep:
                dest = x + cfg.advance
                a, b = tick(x), tick(dest)
                push(
                    i + 1,
                    cost + self.han_cost(a, b) + 0.2,
                    dest,
                    "text",
                    path + ((a, b, None, False),),
                )
                for g, field in enumerate(self.fields):
                    kind = field.kind
                    next_i = i + len(field.words[0])
                    if (
                        next_i > count
                        or (i and kind == "index")
                        or (kind == "punct" and next_i < count)
                    ):
                        continue
                    if kind in _SEPARATORS and (
                        prev in ("text", "begin", "punct") or next_i == count
                    ):
                        continue
                    gap_allowed = (
                        kind == "clock" and cfg.gap and prev not in ("clock", "hyphen", "dash")
                    )
                    for gap in (0.0, cfg.gap) if gap_allowed else (0.0,):
                        z = x + gap
                        dest = float(z + field.advances[-1])
                        if not feasible(next_i, dest):
                            continue
                        ticks = tuple(tick(z + w) for w in field.advances)
                        value, word = self.field_cost(g, ticks)
                        prior = field_prior(prev, kind, field.cost) * opts.field_prior
                        edges = tuple(
                            (a, b, c, bool(gap and not j))
                            for j, (a, b, c) in enumerate(zip(ticks, ticks[1:], word))
                        )
                        push(
                            next_i,
                            cost + value + prior + (2 if gap else 0),
                            dest,
                            kind,
                            path + edges,
                        )
        return sorted(states[-1].values(), key=lambda v: v[0])

    def decode(self, path):
        """Viterbi over unrestricted slots, keeping the recognized fields intact."""
        engine = self.engine
        alphabet = self.proj.bank.chars
        previous = np.array([-1])
        costs = np.zeros(1)
        history = []
        for pen, stop, char, space in path:
            if char is None:
                loss = self._loss(pen, stop, self.han)
                use = loss <= loss.min() + engine.options.retain
                indices, visual = self.han[use], loss[use]
            else:
                indices, visual = np.array([alphabet.index(char)]), np.zeros(1)
            scores, parents = engine.predecessors(previous, costs, indices, True)
            costs = scores + visual
            previous = indices
            history.append((indices, parents, pen, space))
        result = []
        j = costs.argmin()
        for ids, parents, pen, space in reversed(history):
            x = pen / self.cfg.phases - (self.cfg.gap if space else 0)
            result.append((alphabet[ids[j]], x, space))
            j = parents[j]
        return result[::-1]


def schedule_paths(engine, start, end, count, k):
    """Use the schedule branch only for lines with explicit temporal or list markers."""
    fields = compile_fields(engine.proj)
    if "C" not in engine.tags or not fields:
        return []
    decoder = ScheduleSearch(engine, fields)
    candidates = []
    try:
        for i, offset in enumerate(engine.cfg.offsets):
            paths = decoder.search(start + offset, end, count)
            for score, _, _, path in paths[:k]:
                penalty = engine.options.offset_penalty if i else 0
                candidates.append((score + penalty, path, offset))
        if not candidates:
            return []
        best = min(candidates, key=lambda item: item[0])[1]
        fixed = "".join(c or "*" for _, _, c, _ in best)
        if not any(char in fixed for char in "年月日:") and not (
            "、" in fixed and fixed.split("、", 1)[0].isdigit()
        ):
            return []
        return [(float(score), decoder.decode(path), offset) for score, path, offset in candidates]
    finally:
        decoder.close()
