"""Conservative date consistency for fixed-width, independently scored text.

The input text supplies the punctuation and boundaries. Only existing digit
and weekday positions can change; visual costs remain the primary constraint.
"""

import calendar
import datetime as dt
import re
from collections import Counter
from itertools import product

import numpy as np

_DIGIT = r"[0-9]"
_DATE = re.compile(
    rf"(?:(?P<year>{_DIGIT}{{4}})年)?(?P<month>{_DIGIT}{{1,2}})月"
    rf"(?P<day>{_DIGIT}{{1,2}})(?P<suffix>日)?"
    r"(?:[（(]周(?P<weekday>[一二三四五六日天])[）)])?"
)
_SHORT = re.compile(
    rf"(?<![0-9])(?P<day>{_DIGIT}{{1,2}})日(?:[（(]周(?P<weekday>[一二三四五六日天])[）)])?"
)
_YEAR = re.compile(r"(?<![0-9])([0-9]{4})年")
_WEEK = "一二三四五六日"
_MAX_CHAR = 2.0
_MAX_GROUP = 4.0


def _valid(month, day, year=None):
    if not 1 <= month <= 12 or day < 1:
        return False
    if year is None:
        return day <= (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[month - 1]
    return 1 <= year <= 9999 and day <= calendar.monthrange(year, month)[1]


_CLOCK = re.compile(r"(?<![0-9])(?:[01]?[0-9]|2[0-3]):[0-5][0-9](?![0-9])")


def temporal_fields(text):
    """Count distinct complete dates and clocks in one tentative line."""
    fields = {("time", *map(int, m.group().split(":"))) for m in _CLOCK.finditer(text)}
    for m in _DATE.finditer(text):
        if not m.group("suffix") or (m.start() and text[m.start() - 1].isdigit()):
            continue
        year = int(m.group("year")) if m.group("year") else None
        month, day = int(m.group("month")), int(m.group("day"))
        if _valid(month, day, year):
            fields.add(("date", year, month, day))
    return len(fields)


def _field_options(text, matrix, index, span, values):
    start, end = span
    old = text[start:end]
    result = []
    for value in values:
        value = str(value)
        if value.isascii() and value.isdigit() and old.isascii() and old.isdigit():
            value = value.zfill(len(old))
        if len(value) != end - start:
            continue
        delta = 0.0
        edits = []
        possible = True
        for offset, (before, after) in enumerate(zip(old, value)):
            if before == after:
                continue
            if before not in index or after not in index:
                possible = False
                break
            base = matrix[start + offset, index[before]]
            new = matrix[start + offset, index[after]]
            if not np.isfinite(base) or not np.isfinite(new) or new - base > _MAX_CHAR:
                possible = False
                break
            delta += float(new - base)
            edits.append((start + offset, after))
        if possible and delta <= _MAX_GROUP:
            result.append((value, delta, edits))
    return result


def _parse(text):
    full = list(_DATE.finditer(text))
    tokens = [
        dict(
            match=m,
            month=m.span("month"),
            day=m.span("day"),
            year=m.span("year") if m.group("year") else None,
            weekday=m.span("weekday") if m.group("weekday") else None,
            inherited=None,
        )
        for m in full
    ]
    for m in _SHORT.finditer(text):
        if any(m.start() < t["match"].end() and m.end() > t["match"].start() for t in tokens):
            continue
        previous = [t for t in tokens if t["match"].end() <= m.start()]
        if not previous:
            continue
        prev = max(previous, key=lambda t: t["match"].end())
        # Only a pair is jointly optimized. A third mention has no explicit
        # month from which to build a second pair, so leave it untouched.
        if prev["month"] is None:
            continue
        between = text[prev["match"].end() : m.start()]
        if not re.fullmatch(r"[、，,和及至~～\-—\s]{1,4}", between):
            continue
        tokens.append(
            dict(
                match=m,
                month=None,
                day=m.span("day"),
                year=None,
                weekday=m.span("weekday") if m.group("weekday") else None,
                inherited=prev,
            )
        )
    return sorted(tokens, key=lambda t: t["match"].start())


def _options(text, matrix, index, token, years, supported_year, inherited_month=None):
    months = (
        [(str(inherited_month), 0.0, [])]
        if token["month"] is None
        else _field_options(text, matrix, index, token["month"], range(1, 13))
    )
    days = _field_options(text, matrix, index, token["day"], range(1, 32))
    if token["year"]:
        old = text[slice(*token["year"])]
        year_values = sorted(set(years) | {old})
        choices = _field_options(text, matrix, index, token["year"], year_values)
    else:
        choices = [(str(supported_year), 0.0, [])] if supported_year else [(None, 0.0, [])]
    result = []
    for (ms, mc, me), (ds, dc, de), (ys, yc, ye) in product(months, days, choices):
        m, d = int(ms), int(ds)
        year = int(ys) if ys is not None else None
        if not _valid(m, d, year):
            continue
        edit_cost = mc + dc + yc
        if edit_cost > _MAX_GROUP:
            continue
        weekdays = [(0.0, [], 0.0)]
        if token["weekday"] and year is not None:
            expected = _WEEK[dt.date(year, m, d).weekday()]
            old = text[slice(*token["weekday"])]
            weekdays = []
            # Retain the unmodified weekday with a soft mismatch penalty.
            weekdays.append(
                (0.0, [], 0.0 if old == expected or (old == "天" and expected == "日") else 4.0)
            )
            if old != expected and not (old == "天" and expected == "日"):
                for _, cost, edits in _field_options(
                    text, matrix, index, token["weekday"], [expected]
                ):
                    weekdays.append((cost, edits, 0.0))
        for wc, we, penalty in weekdays:
            if edit_cost + wc > _MAX_GROUP:
                continue
            # A supported year is a modest tie-breaker, never an unchecked replacement.
            prior = -0.4 if token["year"] and supported_year == year else 0.0
            result.append(
                dict(
                    month=m,
                    day=d,
                    year=year,
                    delta=edit_cost + wc,
                    edits=me + de + ye + we,
                    score=edit_cost + wc + penalty + prior,
                    constraint=penalty + prior,
                )
            )
    result.sort(key=lambda x: (x["score"], len(x["edits"])))
    retained = result[:48]
    for item in result[48:]:
        if not item["edits"]:
            retained.append(item)
            break
    return retained


def _range_penalty(a, b):
    if a["year"] is None or b["year"] is None:
        return 0.0
    left = dt.date(a["year"], a["month"], a["day"])
    right = dt.date(b["year"], b["month"], b["day"])
    days = (right - left).days
    if days < 0:
        return 6.0 + min(-days / 365, 1.0)
    return min(days * 0.012, 2.0) - (
        0.15 if a["year"] == b["year"] and a["month"] == b["month"] else 0
    )


def refine_dates(texts, costs, chars):
    """Return fixed-length date edits and a JSON-compatible, position-level audit.

    Cost matrices compare same-position glyphs; infinity marks incompatibility.
    The method deliberately leaves unresolved inputs unchanged.
    """
    if not isinstance(texts, dict) or set(texts) != set(costs):
        raise ValueError("texts and costs must have identical keys")
    if not isinstance(chars, str) or len(set(chars)) != len(chars):
        raise ValueError("chars must be a string with unique characters")
    index = {c: i for i, c in enumerate(chars)}
    for key, text in texts.items():
        if not isinstance(key, str) or not isinstance(text, str):
            raise ValueError("line ids and texts must be strings")
        matrix = np.asarray(costs[key])
        if matrix.shape != (len(text), len(chars)) or np.isnan(matrix).any() or (matrix < 0).any():
            raise ValueError("cost matrices must match text and be nonnegative, without NaNs")
    counts = Counter(m.group(1) for text in texts.values() for m in _YEAR.finditer(text))
    ranked = counts.most_common()
    supported = (
        int(ranked[0][0])
        if ranked
        and ranked[0][1] >= 2
        and (len(ranked) == 1 or ranked[0][1] > ranked[1][1])
        and int(ranked[0][0]) > 0
        else None
    )
    years = [year for year in counts if int(year) > 0]
    output = dict(texts)
    changes = []
    # Repeated two-day mentions in another line are weak supporting evidence.
    # Store only structure already present in the input.
    repeated = []
    for source, text in texts.items():
        parsed = _parse(text)
        for previous, following in zip(parsed, parsed[1:]):
            if following["inherited"] is previous:
                repeated.append(
                    (
                        source,
                        int(text[slice(*previous["month"])]),
                        int(text[slice(*previous["day"])]),
                        int(text[slice(*following["day"])]),
                    )
                )
    # Resolve explicit weekdays before using the resulting dates as evidence
    # for abbreviated references. Preserve the original output order.
    for key, text in sorted(texts.items(), key=lambda kv: "周" not in kv[1]):
        matrix = np.asarray(costs[key])
        tokens = _parse(text)
        current = list(text)
        used = set()
        for i, tok in enumerate(tokens):
            if i in used or tok["inherited"] is not None:
                continue
            first = _options(text, matrix, index, tok, years, supported)
            if not first:
                continue
            partner = tokens[i + 1] if i + 1 < len(tokens) else None
            between = text[tok["match"].end() : partner["match"].start()] if partner else ""
            is_range = bool(
                partner
                and tok["year"]
                and partner["year"]
                and re.fullmatch(r"\s*[-–—~～至]\s*", between)
            )
            inherited = bool(partner and partner["inherited"] is tok)
            pair = is_range or inherited
            candidates = []
            for a in first:
                if pair:
                    second = _options(
                        text,
                        matrix,
                        index,
                        partner,
                        years,
                        supported,
                        a["month"] if inherited else None,
                    )
                    for b in second:
                        if a["delta"] + b["delta"] > _MAX_GROUP:
                            continue
                        constraint = (
                            a["constraint"]
                            + b["constraint"]
                            + (_range_penalty(a, b) if is_range else 0)
                        )
                        if inherited:
                            # Adjacent short dates normally share a month and progress forward.
                            constraint += 0 if b["day"] >= a["day"] else 2.0
                            constraint += min(abs(b["day"] - a["day"]) * 0.04, 1.0)
                            supported_pair = any(
                                source != key and (m, d1, d2) == (a["month"], a["day"], b["day"])
                                for source, m, d1, d2 in repeated
                            )
                            weekdays_compatible = a["constraint"] < 1 and b["constraint"] < 1
                            if supported_pair and weekdays_compatible:
                                constraint -= 1.5
                        candidates.append(
                            (
                                a["delta"] + b["delta"] + constraint,
                                a["edits"] + b["edits"],
                                a["delta"] + b["delta"],
                                constraint,
                            )
                        )
                else:
                    candidates.append((a["score"], a["edits"], a["delta"], a["constraint"]))
            if not candidates:
                continue
            baseline = [c for c in candidates if not c[1]]
            # If an invalid input has no unedited valid candidate, require a valid
            # correction with small visual cost; otherwise preserve ties unchanged.
            best = min(candidates, key=lambda c: (c[0], len(c[1])))
            baseline_score = min((c[0] for c in baseline), default=4.0)
            baseline_constraint = min((c[3] for c in baseline), default=4.0)
            if best[1] and best[0] < baseline_score - 1e-9 and best[3] < baseline_constraint - 1e-9:
                for pos, value in best[1]:
                    current[pos] = value
                    changes.append(
                        dict(
                            line=key,
                            position=pos + 1,
                            before=text[pos],
                            after=value,
                            reason="date_consistency",
                        )
                    )
            if pair:
                used.add(i + 1)
        # Apply a supported year to standalone year fields, not fields handled above.
        occupied = [t["year"] for t in tokens if t["year"]]
        if supported is not None:
            for match in _YEAR.finditer(text):
                span = match.span(1)
                if span in occupied:
                    continue
                options = _field_options(text, matrix, index, span, [str(supported)])
                if options and options[0][2] and options[0][1] < 0.4:
                    for pos, value in options[0][2]:
                        current[pos] = value
                        changes.append(
                            dict(
                                line=key,
                                position=pos + 1,
                                before=text[pos],
                                after=value,
                                reason="supported_year",
                            )
                        )
        output[key] = "".join(current)
        if supported and "周" in text:
            parsed = _parse(output[key])
            for a, b in zip(parsed, parsed[1:]):
                if b["inherited"] is not a or not (a["weekday"] and b["weekday"]):
                    continue
                month = int(output[key][slice(*a["month"])])
                days = [int(output[key][slice(*part["day"])]) for part in (a, b)]
                if all(
                    _valid(month, day, supported)
                    and _WEEK[dt.date(supported, month, day).weekday()]
                    == output[key][slice(*part["weekday"])].replace("天", "日")
                    for day, part in zip(days, (a, b))
                ):
                    repeated.append((key, month, *days))
    return output, dict(supported_year=supported, year_support=dict(counts), changes=changes)


def check_dates(table, prediction, out):
    """Validate layouts and preserve the original predictions alongside a separate audit."""
    from .workflow import digest, fresh, read_json, write_json

    meta = read_json(table / "substitutions.json")
    if "deltas_sha256" in meta and meta["deltas_sha256"] != digest(table / "deltas.npz"):
        raise ValueError("替换表与误差矩阵的哈希不一致")
    texts = read_json(prediction)
    if meta.get("prediction_sha256") and digest(prediction) != meta["prediction_sha256"]:
        raise ValueError("日期复核需要与替换表相同的原始预测")
    costs = {}
    with np.load(table / "deltas.npz", allow_pickle=False) as data:
        for line in meta["lines"]:
            if line["text"] != texts.get(line["id"]) or line["id"] in costs:
                raise ValueError("日期复核行号或文本不一致")
            costs[line["id"]] = (
                data[line["array"]] if line.get("array") else np.empty((0, len(meta["charset"])))
            )
    result, audit = refine_dates(texts, costs, meta["charset"])
    fresh(out)
    write_json(out / "prediction.json", result)
    write_json(out / "audit.json", audit)
    return result
