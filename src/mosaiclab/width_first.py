"""Experimental width-first search for sparsely point-sampled mixed text.

The first pass marginalizes individual characters inside each width class.
It retains the most likely segmentation for each (rounded pen, last class).
A second pass recovers a string for each path with a character bigram model.
The two passes are approximate and their costs differ from joint decoding.
"""

import math
import unicodedata
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .joint import _category


@dataclass(frozen=True)
class WidthOptions:
    latin: bool = True
    half_end: bool = False
    offset_penalty: float = 1.5
    column_cap: float = 13.0
    retain: float = 14.0
    latin_tail: float = 4.1
    schedule: bool = False
    field_sigma: float = 0.095
    field_cap: float = 7.0
    field_prior: float = 1.2
    symbols: bool = False
    fallback_latin: bool = False

    def __post_init__(self):
        if type(self.symbols) is not bool or type(self.fallback_latin) is not bool:
            raise ValueError("symbols 和 fallback_latin 应为布尔值")
        if not 0 <= self.latin_tail <= 100:
            raise ValueError("latin_tail 应在 [0, 100] 内")
        if type(self.schedule) is not bool or (self.schedule and self.latin):
            raise ValueError("schedule 只支持不混排英文字母的行，请关闭 latin")
        if not (
            1e-6 <= self.field_sigma <= 10
            and 0 < self.field_cap <= 100
            and 0 <= self.field_prior <= 100
        ):
            raise ValueError("日期字段参数超出范围")
        if type(self.latin) is not bool or type(self.half_end) is not bool:
            raise ValueError("latin 和 half_end 应为布尔值")
        if not all(math.isfinite(v) and v >= 0 for v in (self.offset_penalty, self.retain)):
            raise ValueError("候选与偏移代价应为非负有限值")
        if not 0 < self.column_cap <= 100:
            raise ValueError("column_cap 应在 (0, 100] 内")


def group_keys(proj, latin, symbols=False):
    """Keep widths separate, even for two letters of the same script."""
    groups = {}
    for i, char in enumerate(proj.text):
        if not proj.valid[i]:
            continue
        category = _category(char)
        if category in (0, 1) and char != "…":
            key = "C"
        elif char.isascii() and char.isdigit():
            key = "G" if i >= len(proj.bank.chars) else "D"
        elif char in "-–:":
            key = char
        elif latin and category == 3 and i < len(proj.bank.chars):
            key = "L"
        elif symbols and unicodedata.category(char)[0] in ("P", "S"):
            key = "P"
        else:
            continue
        groups.setdefault((key, float(proj.widths[i])), []).append(i)
    return groups


def transition_cost(previous, current, latin_tail=4.1, symbols=False):
    """Weak priors for Chinese prose with optional numeric fields and abbreviations."""
    digit = previous == "D"
    if previous == "S":
        return 0.1 if current == "D" else math.inf
    if current == "C":
        return 0.78 if digit else 0.17
    if current == "L":
        if previous == "LL":
            return latin_tail
        return 4.1 if previous == "L" else 7.9
    if current == "D":
        return 0.73 if digit else 2.8
    if current == "G":
        return 6.0 if previous == "C" else math.inf
    if current == "P" or (symbols and not digit and current in "-–:"):
        return 5.0 if previous in ("L", "LL", "P", "D") else 9.0
    if not digit:
        return math.inf
    return 4.0 if current == ":" else 4.2


def _ownership(pen, end, period, phases, count):
    """Assign points to disjoint [floor(left), floor(right)) pixel intervals."""
    samples = np.arange(count) * (period // phases) + pen // period * (period // phases)
    return (samples >= pen // phases) & (samples < np.asarray(end)[..., None] // phases)


class WidthSearch:
    def __init__(self, proj, options, lm):
        self.proj, self.options, self.lm = proj, options, lm
        self.cfg = proj.cfg
        groups = group_keys(proj, options.latin, options.symbols)
        self.members = [np.asarray(v, dtype=int) for v in groups.values()]
        self.ending = [
            np.array([i for i in m if proj.text[i] in "。？！；：，、）】》"], dtype=int)
            for m in self.members
        ]
        self.widths = np.array([w for _, w in groups])
        self.tags = [t for t, _ in groups]
        self.penalties = {
            prev: np.array(
                [transition_cost(prev, t, options.latin_tail, options.symbols) for t in self.tags]
            )
            for prev in ("C", "D", "L", "LL", "S", "P")
        }
        self.start_log = np.zeros(len(proj.text))
        if lm is not None:
            self.start_log = lm.transition(np.array([-1]), proj.ids)[0].clip(-12, -3)
        self.rarity = (
            self.cfg.frequency_weight * lm.rarity()
            if self.cfg.frequency_weight and lm is not None
            else None
        )
        self.log_prior = np.zeros(len(proj.text))
        self.group_idx = np.zeros(len(proj.text), dtype=int)
        self.flat = np.array([], dtype=int)
        self.at = np.array([], dtype=int)
        if self.members:
            self.flat = np.concatenate(self.members)
            self.at = np.cumsum([0] + [len(m) for m in self.members[:-1]])
        for g, members in enumerate(self.members):
            self.group_idx[members] = g
            values = self.start_log[members] * (0.36 if self.tags[g] == "C" else 0.0)
            if self.rarity is not None:
                values -= self.rarity[proj.ids[members]]
            self.log_prior[members] = values - np.log(np.exp(values).sum())
        self.local = lru_cache(maxsize=4096)(self._local)

    def _errors(self, pen, indices):
        p = self.proj
        col, phase = divmod(pen, p.period)
        start = col + p.pad
        diff = p.project(phase)[indices] - p.obs[start : start + p.cols]
        return np.square(diff).sum(axis=2) / (2 * self.cfg.sigma**2)

    def _local(self, pen, end_columns):
        # The destination of a short glyph can round to the current column.
        # Include the ownership boundary in the cache key for fractional pens.
        errors = np.minimum(self._errors(pen, slice(None)), self.options.column_cap)
        keep = _ownership(
            pen, np.asarray(end_columns), self.proj.period, self.cfg.phases, self.proj.cols
        )
        loss = (errors * keep[self.group_idx]).sum(axis=1)
        weights = np.exp(np.maximum(self.log_prior - loss, -500.0))
        return -np.log(np.add.reduceat(weights[self.flat], self.at))

    def paths(self, start, end, count):
        if not self.members:
            return []
        cfg = self.cfg
        lo, hi = self.widths.min(), self.widths.max()
        states = [(0.0, start, "C", ())]
        for i in range(count):
            left = count - i - 1
            found = {}
            for cost, x, prev, path in states:
                pen = math.floor(x * cfg.phases + 0.5)
                dest = x + self.widths
                stops = np.floor(dest * cfg.phases + 0.5).astype(int)
                score = cost + self.local(pen, tuple(stops)) + self.penalties[prev]
                use = (
                    (dest + left * hi >= end - cfg.slack * cfg.size)
                    & (dest + left * lo <= end + cfg.advance * 0.6)
                    & np.isfinite(score)
                )
                for g in np.flatnonzero(use):
                    tag = self.tags[g]
                    state = "S" if tag in "-–:" else "D" if tag == "G" else tag
                    if state == "S" and self.options.symbols and (prev != "D" or not left):
                        state = "P"
                    # Distinguish a run from a single letter only when its
                    # continuation cost differs, preserving legacy pruning.
                    if tag == "L" and prev in ("L", "LL") and self.options.latin_tail != 4.1:
                        state = "LL"
                    if not left and state == "S":
                        continue
                    value = float(score[g])
                    target = float(dest[g])
                    half = False
                    if not left:
                        error = abs(target - end + 1)
                        scale = max(0.5, cfg.width_sigma * cfg.size)
                        value += (error / scale) ** 2
                        if self.options.half_end and self.ending[g].size:
                            # Only punctuation may end outside the measured box.
                            mask = _ownership(
                                pen, stops[g], self.proj.period, cfg.phases, self.proj.cols
                            )
                            loss = self._errors(pen, self.ending[g])[:, mask]
                            loss = np.minimum(loss, self.options.column_cap).sum(1)
                            likelihood = np.exp(np.maximum(-loss, -500.0)).mean()
                            short = cost + self.penalties[prev][g] - math.log(likelihood) + 2.0
                            short += ((target - end - cfg.advance / 2) / scale) ** 2
                            if short < value:
                                value, half = short, True
                    key = (int(stops[g]), state)
                    if key not in found or value < found[key][0]:
                        found[key] = (value, target, state, path + ((pen, int(stops[g]), g, half),))
            states = sorted(found.values(), key=lambda v: v[0] - cfg.progress * v[1])[: cfg.beam]
            if not states:
                break
        return sorted(states, key=lambda v: v[0])

    def predecessors(self, prev, values, ids, use_lm):
        # Keep the matrix bounded for all-white windows with many exact ties.
        parents = np.full(len(ids), values.argmin(), dtype=int)
        scores = np.full(len(ids), values.min())
        if self.lm is not None and use_lm and self.cfg.lm_weight:
            for first in range(0, len(ids), 128):
                block = slice(first, first + 128)
                loss = -self.lm.transition(prev, ids[block])
                fallback = -self.start_log[ids[block]].clip(-10, -5) + 1
                costs = values[:, None] + self.cfg.lm_weight * np.minimum(loss, fallback)
                scores[block] = costs.min(0)
                parents[block] = costs.argmin(0)
        if use_lm and self.rarity is not None:
            scores = scores + self.rarity[ids]
        return scores, parents

    def recover(self, path):
        p = self.proj
        prev = np.array([-1])
        values = np.zeros(1)
        history = []
        for pen, stop, g, half in path:
            members = self.ending[g] if half else self.members[g]
            mask = _ownership(pen, stop, p.period, self.cfg.phases, p.cols)
            errors = self._errors(pen, members)[:, mask].sum(1)
            use = errors <= errors.min() + self.options.retain
            letters = members[use]
            ids = p.ids[letters]
            scores, parents = self.predecessors(prev, values, ids, self.tags[g] == "C")
            history.append((letters, parents, pen))
            values = scores + errors[use]
            prev = ids
        result = []
        index = values.argmin()
        for letters, parents, pen in reversed(history):
            letter = letters[index]
            result.append(
                (p.text[letter], pen / self.cfg.phases, bool(letter >= len(p.bank.chars)))
            )
            index = parents[index]
        return result[::-1]


def width_paths(proj, options, start, end, count, lm, k):
    if proj.mode != "point":
        raise ValueError("width_first 仅支持 point")
    engine = WidthSearch(proj, options, lm)
    pool = []
    try:
        if options.schedule:
            from .schedule import schedule_paths

            scheduled = schedule_paths(engine, start, end, count, k)
            if scheduled:
                return scheduled
            if options.fallback_latin:
                # Auto-detection found dates elsewhere. This line has no field pattern.
                fallback = replace(options, schedule=False, latin=True, fallback_latin=False)
                return width_paths(proj, fallback, start, end, count, lm, k)
        for i, offset in enumerate(proj.cfg.offsets):
            penalty = options.offset_penalty if i else 0
            paths = engine.paths(start + offset, end, count)
            for cost, _, _, path in paths[:k]:
                pool.append((cost + penalty, engine.recover(path), offset))
    finally:
        engine.local.cache_clear()
    return pool
