"""Joint layout and text search for rectangular mosaics.

A hypothesis carries the *unrounded* pen position and the predicted ink in
the current unfinished column. Close that column only after adding the next
glyph. This also handles several narrow glyphs sharing a column. All supported
glyphs are scored at an active pen, but beam pruning makes search approximate.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .renderer import render_glyphs
from .workflow import (
    alphabet,
    digest,
    find_grid,
    fresh,
    model,
    parse_lines,
    read_json,
    resolve,
    write_json,
)


@dataclass(frozen=True)
class Layout:
    size: float
    advance: float
    baseline: int
    offsets: tuple[float, ...] = (0.0,)
    phases: int = 4
    hint: str = "none"
    punctuation: bool = False
    gamma: float = 1.0
    gain: float = 1.0
    gap: float = 0.0
    sigma: float = 0.04
    beam: int = 48
    lm_weight: float = 0.5
    category_weight: float = 1.0
    run_bonus: float = 1.5
    progress: float = 1.0
    slack: float = 0.48
    border: float = 0.0
    width_sigma: float = 0.105
    frequency_weight: float = 0.0

    def __post_init__(self):
        if not 0 <= self.border <= 1 or not 0 < self.width_sigma <= 1:
            raise ValueError("border 和 width_sigma 应在 0..1 内，width_sigma 须大于 0")
        if not self.offsets or any(
            not math.isfinite(x) or abs(x) > self.size for x in self.offsets
        ):
            raise ValueError("offsets 需要至少一个有限的行首偏移，最大一个字号")
        if any(type(x) is not int for x in (self.baseline, self.phases, self.beam)):
            raise ValueError("baseline, phases, beam 须为整数")
        if not (
            1 <= self.size <= 512
            and 0 < self.advance <= 2 * self.size
            and 0 <= self.gap <= self.size
        ):
            raise ValueError("字号、字距或间距无效")
        if not (
            1 <= self.phases <= 16
            and 1 <= self.beam <= 4096
            and abs(self.baseline) <= 2 * self.size
        ):
            raise ValueError("需要 1..16 个相位、1..4096 条路径和有效基线")
        if not (0 < self.gamma <= 8 and 0 < self.gain <= 4 and 1e-6 <= self.sigma <= 10):
            raise ValueError("gamma、gain 和 sigma 应为正数且在合理范围内")
        if not all(
            0 <= x <= 100
            for x in (
                self.lm_weight,
                self.frequency_weight,
                self.category_weight,
                self.run_bonus,
                self.progress,
                self.slack,
            )
        ):
            raise ValueError("搜索权重应在 0..100 之间")


def layout_for(job, row):
    options = {**job.get("joint", {}), **row.get("joint", {})}
    options.setdefault("size", job["size"])
    options.setdefault("advance", options["size"])
    options.setdefault("baseline", round(options["size"] * 0.85))
    if "offsets" in options:
        options["offsets"] = tuple(options["offsets"])
    return Layout(**options)


def _category(char):
    if "\u4e00" <= char <= "\u9fff":
        return 0
    if char in "，。？！：（）《》、【】；…":
        return 1
    if char.isdigit():
        return 2
    if char.isascii() and char.isalpha():
        return 3
    return 4 if char in ".:/-–_%!?()@" else 5


def _shift_punctuation(ink, chars, size):
    # Some UI renderers put the ink in one half of a full-width cell.
    distance = round(size / 4)
    if not distance:
        return
    for i, c in enumerate(chars):
        if c == "（":
            ink[i, :, distance:] = ink[i, :, :-distance].copy()
            ink[i, :, :distance] = 0
        elif c in "）；，：！？":
            ink[i, :, :-distance] = ink[i, :, distance:].copy()
            ink[i, :, -distance:] = 0


class FontBank:
    def __init__(self, font, index, chars):
        self.font, self.index, self.chars = font, index, chars
        self.get = lru_cache(maxsize=16)(self._get)

    def _get(self, size, hint, phase):
        return render_glyphs(self.font, size, self.chars, index=self.index, hint=hint, phase=phase)


def _observations(image, box, step, origin, bg, fg):
    if not 0 <= bg <= 255 or not 0 <= fg <= 255 or bg == fg:
        raise ValueError("前景和背景须为不同的 0..255 灰度")
    left, top, right, bottom = box
    xs = np.arange(left - (left - origin[0]) % step, right, step)
    ys = np.arange(top - (top - origin[1]) % step, bottom, step)
    # The mask can stop partway through the first cell. Sample inside the box.
    block = np.asarray(image.crop(box).convert("RGB"), dtype=np.float32)[:, :, 1]
    grid = block[np.ix_((ys - top).clip(0), (xs - left).clip(0))]
    return ((grid - bg) / (fg - bg)).T.clip(0, 1), int(xs[0]), ys - top


class _Projection:
    def __init__(self, bank, layout, obs, ys, step, mode):
        cfg = layout
        self.cfg, self.bank, self.step, self.mode = layout, bank, step, mode
        self.ys = ys - layout.baseline
        self.period = step * cfg.phases
        # A second version of each Latin letter or digit can carry extra spacing.
        # Preserve the original language-model id in both versions.
        gaps = np.array(
            [i for i, c in enumerate(bank.chars) if cfg.gap and c.isascii() and c.isalnum()], int
        )
        self.ids = np.r_[np.arange(len(bank.chars)), gaps]
        self.gaps = len(gaps)
        self.text = bank.chars + "".join(bank.chars[i] for i in gaps)
        a = bank.get(cfg.size, cfg.hint, 0.0)
        advances = a.advances[self.ids]
        self.valid = (
            a.supported[self.ids] & (advances > cfg.size * 0.15) & (advances < cfg.size * 1.06)
        )
        self.widths = np.clip(advances * cfg.advance / cfg.size, 1, cfg.advance)
        if self.gaps:
            self.widths[-self.gaps :] += cfg.gap
        self.cols = math.ceil((cfg.advance + cfg.gap) / step) + 2
        pad = self.cols + math.ceil(cfg.size / step) + 1
        self.pad = pad
        # Uniform ink in the two edge columns can come from a bubble outline.
        # Shrink only the column mean, retaining vertical shape information.
        self.edges = (0, len(obs) - 1) if len(obs) > 1 and len(ys) > 1 else ()
        self.shrink = 1 - math.sqrt(1 - cfg.border)
        self.obs = np.pad(obs, ((pad, pad * 2), (0, 0)))
        self.rows = len(ys)
        self.integrals = lru_cache(maxsize=cfg.phases)(self._integrals)
        self.project = lru_cache(maxsize=64)(self._project)
        self.local = lru_cache(maxsize=64)(self._local)

    def _integrals(self, phase):
        cfg = self.cfg
        atlas = self.bank.get(cfg.size, cfg.hint, phase / cfg.phases)
        ox, oy = atlas.origin
        g = atlas.ink[:, :, ox:] ** cfg.gamma * cfg.gain
        if cfg.punctuation:
            _shift_punctuation(g, self.bank.chars, cfg.size)
        if self.gaps:
            gap = round(cfg.gap)
            g = np.pad(g[self.ids], ((0, 0), (0, 0), (0, gap)))
            g[-self.gaps :] = np.roll(g[-self.gaps :], gap, axis=-1)
        # Clip negative bearings/overhangs to the character advance.
        g *= np.arange(g.shape[2])[None, None, :] < np.ceil(
            self.widths[:, None, None] + phase / cfg.phases
        )
        y = np.arange(g.shape[1]) - oy
        if self.mode == "point":
            kernel = (self.ys[:, None] == y[None, :]).astype("f")
        else:
            kernel = (
                (self.ys[:, None] <= y[None, :]) & ((self.ys[:, None] + self.step) > y[None, :])
            ).astype("f") / self.step**2
        strip = g.transpose(0, 2, 1) @ kernel.T
        if self.mode == "point":
            return np.pad(strip, ((0, 0), (0, 1), (0, 0)))
        return np.pad(strip.cumsum(1), ((0, 0), (1, 0), (0, 0)))

    def _project(self, phase):
        integrals = self.integrals(phase % self.cfg.phases)
        x = np.arange(self.cols + 1) * self.step - phase // self.cfg.phases
        if self.mode == "point":
            ix = np.where(x[:-1] < 0, integrals.shape[1] - 1, x[:-1]).clip(
                max=integrals.shape[1] - 1
            )
            return integrals[:, ix, :].copy()
        return np.diff(integrals[:, x.clip(0, integrals.shape[1] - 1), :], axis=1).copy()

    def _local(self, pen):
        col, phase = divmod(pen, self.period)
        k = col + self.pad
        delta = self.obs[k : k + self.cols] - self.project(phase)
        if self.shrink:
            for edge in self.edges:
                if 0 <= edge - col < self.cols:
                    part = delta[:, edge - col, :]
                    part -= self.shrink * part.mean(1, keepdims=True)
        costs = (delta**2).sum(2)
        return delta[:, 0].copy(), np.pad(costs.cumsum(1), ((0, 0), (1, 0)))

    def loss(self, pens, tails, closed, last):
        costs = np.empty(closed.shape, dtype="f")
        for u in np.unique(pens):
            rows = np.flatnonzero(pens == u)
            first, total = self.local(int(u))
            tail = tails[rows]
            if self.shrink and int(u) // self.period in self.edges:
                tail -= self.shrink * tail.mean(1, keepdims=True)
            # ||target-glyph-tail||² minus ||target-glyph||², shared first column.
            shared = (tail**2).sum(1, keepdims=True) - 2 * (tail @ first.T)
            if last:
                costs[rows] = total[:, -1] + shared
            else:
                costs[rows] = total[np.arange(len(self.ids)), closed[rows]] + shared * (
                    closed[rows] > 0
                )
        return costs.clip(min=0)

    def next_tail(self, phases, tails, closed, parents, letters):
        out = np.empty((len(letters), self.rows), "f")
        for phase in np.unique(phases):
            rows = np.flatnonzero(phases == phase)
            i, j = letters[rows], parents[rows]
            count = closed[j, i]
            out[rows] = self.project(int(phase))[i, count] + tails[j] * (count[:, None] == 0)
        return out

    def clear(self):
        for f in (self.integrals, self.project, self.local):
            f.cache_clear()


def _prune(costs, beam):
    count = min(beam, int(np.isfinite(costs).sum()))
    if not count:
        return None
    # Preserve deterministic tie order, especially for single-point mosaics.
    flat = costs.ravel()
    threshold = np.partition(flat, count - 1)[count - 1]
    better = np.flatnonzero(flat < threshold)
    equal = np.flatnonzero(flat == threshold)[: count - len(better)]
    flat_ids = np.r_[better[np.argsort(flat[better], kind="stable")], equal]
    return np.divmod(flat_ids, costs.shape[1])


def _decode(proj, start, end, count, lm):
    cfg = proj.cfg
    chars, ids = proj.text, proj.ids
    size = cfg.size
    category = np.array([_category(c) for c in chars] + [0])
    trailing = np.array([c in "，、。！？：；）》】" for c in chars])
    prior = np.array([0, 0.2, 1.0, 3.0, 5.0, 9.0])[category[:-1]] * cfg.category_weight
    if lm is not None:
        if cfg.frequency_weight:
            prior += cfg.frequency_weight * lm.rarity()[ids]
        backoff = (-lm.transition(np.array([-1]), ids)[0]).clip(5, 10).astype("f")

    def tick(x):
        return np.floor(x * cfg.phases + 0.5).astype(np.int64)

    pens = np.array([start], dtype=float)
    before = int(tick(start)) // proj.period
    # Compare across offsets on the same observation window.
    skipped = proj.obs[proj.pad : proj.pad + max(before, 0)]
    skipped_cost = float(np.sum(skipped**2))
    if before > 0 and proj.edges:
        skipped_cost -= cfg.border * float(skipped[0].mean() ** 2) * proj.rows
    scores = np.array([max(0.0, skipped_cost) / (2 * cfg.sigma**2)])
    tails = np.zeros((1, proj.rows), "f")
    prev = np.array([-1])
    history = []
    if not proj.valid.any():
        return []
    min_step = float(proj.widths[proj.valid].min())
    max_step = float(proj.widths[proj.valid].max())
    for i in range(count):
        p = tick(pens)
        dest = pens[:, None] + proj.widths
        q = tick(dest)
        left = count - i - 1
        # Bound width drift without knowing where the digits are.
        valid = (
            proj.valid
            & (dest + max_step * left >= end - size * cfg.slack - 1)
            & (dest + min_step * left <= end + size * 0.85)
        )
        if not valid.any():
            return []
        closed = q // proj.period - p[:, None] // proj.period
        error = proj.loss(p, tails, closed, last=not left)
        score = scores[:, None] + error / (2 * cfg.sigma**2) + prior
        if lm is not None and cfg.lm_weight:
            lang = -lm.transition(np.where(prev == -1, -1, ids[prev]), ids)
            lang = np.minimum(lang, backoff + 1.0)
            if not left:
                lang += np.minimum(-lm.transition(ids, np.array([-1])).T, 8) * 0.5
            score += cfg.lm_weight * lang
        same = (category[prev, None] >= 2) & (category[prev, None] == category[:-1])
        score -= same * cfg.run_bonus
        if proj.gaps:
            score[:, -proj.gaps :] += 3 + np.where(category[prev, None] >= 2, 8, 0)
        if left:
            # Only use this progress term to compare incomplete hypotheses.
            # Short paths would otherwise win by explaining fewer columns.
            target = start + (end - start) * (i + 1) / count
            order = (
                score
                - cfg.progress * (q // proj.period) * proj.rows
                + 0.1 * ((dest - target) / size) ** 2
            )
        else:
            residual = np.minimum(
                abs(dest - end), abs(dest - end - np.where(trailing, 0.46 * size, 0))
            )
            score += (residual / max(0.5, size * cfg.width_sigma)) ** 2
            order = score
        order[~valid] = np.inf
        choice = _prune(order, cfg.beam)
        if choice is None:
            return []
        parents, letters = choice
        pens = dest[parents, letters]
        scores = score[parents, letters]
        tails = proj.next_tail(p[parents] % proj.period, tails, closed, parents, letters)
        history.append((parents, letters, p[parents]))
        prev = letters
    out = []
    for j, value in enumerate(scores):
        path = []
        for back, idx, positions in reversed(history):
            letter = idx[j]
            path.append(
                (
                    chars[letter],
                    float(positions[j] / cfg.phases),
                    bool(letter >= len(proj.bank.chars)),
                )
            )
            j = back[j]
        out.append((float(value), path[::-1]))
    return out


def decode_line(
    image, box, count, step, origin, mode, bg, fg, bank, layout, lm=None, k=3, *, width_first=None
):
    """Return distinct candidate strings and inferred origins for a single line."""
    if mode not in ("mean", "point") or type(step) is not int or step < 1:
        raise ValueError("joint 支持整数网格的 mean 和 point")
    if len(origin) != 2 or any(type(v) is not int for v in origin):
        raise ValueError("origin 应为两个整数")
    if count < 1 or k < 1 or (lm and lm.chars != bank.chars):
        raise ValueError("无效字数、候选数或模型字表")
    if layout.frequency_weight and lm is None:
        raise ValueError("frequency_weight 需要提供语言模型")
    obs, x0, ys = _observations(image, box, step, origin, bg, fg)
    projection = _Projection(bank, layout, obs, ys, step, mode)
    pool = []
    try:
        if width_first is not None:
            from .width_first import WidthOptions, width_paths

            if not isinstance(width_first, dict):
                raise ValueError("width_first 需要配置对象")
            pool = width_paths(
                projection, WidthOptions(**width_first), box[0] - x0, box[2] - x0, count, lm, k
            )
        else:
            for offset in layout.offsets:
                start = box[0] - x0 + offset
                for cost, path in _decode(projection, start, box[2] - x0, count, lm):
                    pool.append((cost, path, offset))
    finally:
        projection.clear()
    found = {}
    for cost, path, offset in sorted(pool, key=lambda item: item[0]):
        text = "".join(c for c, _, _ in path)
        if text not in found:
            found[text] = dict(
                text=text,
                cost=cost,
                offset=offset,
                x=[v + x0 + (layout.gap if gap else 0) for _, v, gap in path],
                spaced=[i for i, (_, _, gap) in enumerate(path) if gap],
            )
        if len(found) >= k:
            break
    return list(found.values())


def _schedule_probe(rows, options, decode):
    """Require two different date/time fields on a single tentative line."""
    from .date_consistency import temporal_fields
    from .width_first import WidthOptions

    normal = dict(options, schedule=False)
    WidthOptions(**normal)
    schedule = dict(options, schedule=True, latin=False, fallback_latin=normal.get("latin", True))
    trials = []
    cache = {}
    for row in rows:
        # Even the shortest pair of month-day or hour-minute fields needs eight slots.
        if row["count"] < 8:
            continue
        candidates = decode(row, schedule)
        cache[row["id"]] = candidates
        count = temporal_fields(candidates[0]["text"]) if candidates else 0
        trials.append(dict(id=row["id"], fields=count))
        if count >= 2:
            return schedule, trials, cache
    return normal, trials, {}


def run_joint(path: Path, out: Path, *, k=3, corpus=None, legacy=None):
    """Read only job, font, image, alphabet and optional local model."""
    job = read_json(path)
    font = resolve(path.parent, job["font"])
    source = resolve(path.parent, job["image"])
    chars = alphabet(job, path.parent)
    bank = FontBank(font, job.get("font_index", 0), chars)
    lm = model(chars, corpus, legacy)
    with Image.open(source) as f:
        im = f.convert("RGB")
    rows = parse_lines(job, im)
    grid = job.get("grid", "auto")
    if grid == "auto":
        grid = find_grid(im, rows)
        if grid.get("confidence", 0) < 0.3:
            raise ValueError("自动网格不可靠，请先用 grid 确认")
    color_font = resolve(path.parent, job["emoji_font"]) if job.get("emoji_font") else None
    if color_font and any(v % grid["step"] for v in grid["origin"]):
        raise ValueError("彩色字体匹配目前要求网格原点位于整图零点")
    fresh(out)

    def decode(row, options):
        return decode_line(
            im,
            row["box"],
            row["count"],
            grid["step"],
            grid["origin"],
            job["mode"],
            row.get("bg", job.get("bg", 255)),
            row.get("fg", job.get("fg", 0)),
            bank,
            layout_for(job, row),
            lm,
            k,
            width_first=options,
        )

    options = job.get("width_first")
    trials = None
    cached = {}
    if isinstance(options, dict) and options.get("schedule") == "auto":
        options, trials, cached = _schedule_probe(rows, options, decode)
    results = []
    for row in rows:
        layout = layout_for(job, row)
        bg = row.get("bg", job.get("bg", 255))
        fg = row.get("fg", job.get("fg", 0))
        candidates = cached.get(row["id"])
        if candidates is None:
            candidates = decode(row, options)
        symbols = []
        if color_font and candidates:
            from .emoji import suggest_symbols

            symbols = suggest_symbols(
                im,
                box=row["box"],
                candidate=candidates[0],
                size=layout.size,
                step=grid["step"],
                font=color_font,
                bg=[bg] * 3,
                mode=job["mode"],
            )
        results.append(
            dict(
                id=row["id"],
                box=row["box"],
                count=row["count"],
                bg=bg,
                fg=fg,
                layout=asdict(layout),
                candidates=candidates,
                symbols=symbols,
            )
        )
    manifest = dict(
        grid=grid,
        mode=job["mode"],
        input_sha256=digest(source),
        font_index=bank.index,
        font_sha256=digest(font),
        job_sha256=digest(path),
        charset=chars,
        lines=results,
        approximate=True,
    )
    if options is not None:
        manifest["width_first"] = options
    if trials is not None:
        manifest["schedule_probe"] = trials
    if color_font:
        manifest["emoji_font_sha256"] = digest(color_font)
    if lm:
        manifest["corpus_sha256"] = digest(corpus or legacy)
    write_json(out / "joint.json", manifest)
    best = {row["id"]: row["candidates"][0]["text"] if row["candidates"] else "" for row in results}
    if color_font:
        write_json(out / "monochrome.json", best)
        for line in results:
            text = list(best[line["id"]])
            for symbol in line["symbols"]:
                text[symbol["position"]] = symbol["matches"][0]["character"]
            best[line["id"]] = "".join(text)
    write_json(out / "prediction.json", best)
    return best
