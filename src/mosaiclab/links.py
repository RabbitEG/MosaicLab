"""Export eligible word connections from a clues directory.

Run with ``python -m mosaiclab.links CLUES --dictionary FILE --out DIR``.
Scores are ranking heuristics, not probabilities or evidence of an answer.
"""

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .workflow import digest, fresh, read_json, write_json


def load_clues(folder):
    meta = read_json(folder / "clues.json")
    if "scores_sha256" in meta and meta["scores_sha256"] != digest(folder / "scores.npz"):
        raise ValueError("clues and scores matrix hashes differ")
    lines = meta["lines"]
    ids = [row["id"] for row in lines]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("line IDs must be unique nonempty strings")
    with np.load(folder / "scores.npz", allow_pickle=False) as z:
        chars = z["charset"].item()
        if not isinstance(chars, str) or not chars or len(set(chars)) != len(chars):
            raise ValueError("invalid charset")
        if z["line_ids"].tolist() != ids:
            raise ValueError("score line IDs differ from clues")
        matrices = []
        for i, row in enumerate(lines):
            matrix = np.asarray(z[str(i)], dtype=float)
            slots = row["slots"]
            limit = row["limit"]
            if (
                isinstance(limit, bool)
                or not isinstance(limit, (int, float))
                or not math.isfinite(limit)
                or limit < 0
            ):
                raise ValueError("invalid eligibility limit")
            if (
                matrix.shape != (len(slots), len(chars))
                or np.isnan(matrix).any()
                or (matrix < 0).any()
            ):
                raise ValueError("invalid score matrix shape or values")
            for j, slot in enumerate(slots):
                letters = slot["chars"]
                errors = slot["errors"]
                if (
                    slot["position"] != j + 1
                    or not isinstance(letters, str)
                    or len(set(letters)) != len(letters)
                    or not set(letters) <= set(chars)
                    or slot["count"] != len(letters)
                    or len(errors) != len(letters)
                    or any(
                        isinstance(e, bool)
                        or not isinstance(e, (int, float))
                        or not math.isfinite(e)
                        or not 0 <= e <= limit
                        for e in errors
                    )
                ):
                    raise ValueError("invalid slot candidates")
                if any(not np.isfinite(matrix[j, chars.index(c)]) for c in letters):
                    raise ValueError("eligible candidate has no finite score")
            for span in row["spans"]:
                pos, length, words = span["position"] - 1, span["length"], span["words"]
                if (
                    type(pos) is not int
                    or type(length) is not int
                    or length < 2
                    or pos < 0
                    or pos + length > len(slots)
                    or span["count"] < len(words)
                    or any(
                        not isinstance(w, str)
                        or len(w) != length
                        or any(c not in slots[pos + k]["chars"] for k, c in enumerate(w))
                        for w in words
                    )
                ):
                    raise ValueError("invalid span candidates")
            matrices.append(matrix.copy())
    return lines, chars, matrices


def dictionary_counts(paths, *, fill=False):
    counts = Counter()
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            parts = line.strip().split("\t")
            word = parts[0]
            if (
                not 2 <= len(word) <= (3 if fill else 4)
                or word.startswith("#")
                or (fill and len(parts) < 2)
            ):
                continue
            count = (
                int(parts[-1])
                if len(parts) > 1 and parts[-1].isascii() and parts[-1].isdigit()
                else 1
            )
            counts[word] += count
    return counts


def topic_units(texts, count_files, term_files):
    counts = Counter()
    for path in count_files:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2 or not parts[1].isascii() or not parts[1].isdigit() or not parts[0]:
                raise ValueError("topic counts must be word<TAB>nonnegative integer")
            counts[parts[0]] += int(parts[1])
    for path in texts:
        for run in re.findall(r"[一-鿿]+", path.read_text(encoding="utf-8-sig")):
            for n in range(2, 5):
                counts.update(run[i : i + n] for i in range(len(run) - n + 1))
    terms = set()
    for path in term_files:
        for word in path.read_text(encoding="utf-8-sig").splitlines():
            word = word.strip()
            if not re.fullmatch(r"[一-鿿]{2,8}", word):
                raise ValueError("official terms must be one 2–8 character Han word per line")
            terms.add(word)
            counts.setdefault(word, 0)
    return counts, terms


def build(
    folder,
    out,
    dictionaries,
    topic=(),
    topic_counts=(),
    terms=(),
    style="game",
    slot_limit=None,
    game_words=18,
    span_words=7,
    pair_top=24,
    triple_top=6,
    triple_words=8,
    topic_words=25,
    fill_topic_words=15,
    fill_ends=2,
    fill_triple_words=12,
    fill_pair_top=32,
):
    if style not in ("game", "connections", "fill"):
        raise ValueError("invalid style")
    if slot_limit is None:
        slot_limit = {"game": 70, "connections": 30, "fill": 6}[style]
    limits = [
        slot_limit,
        game_words,
        span_words,
        pair_top,
        triple_top,
        triple_words,
        topic_words,
        fill_topic_words,
        fill_ends,
        fill_triple_words,
        fill_pair_top,
    ]
    if any(type(n) is not int or n < 1 for n in limits):
        raise ValueError("all limits must be positive integers")
    lines, chars, matrices = load_clues(folder)
    index = {c: i for i, c in enumerate(chars)}
    dictionary = dictionary_counts(dictionaries, fill=style == "fill")
    units, official = topic_units(topic, topic_counts, terms)
    output = []
    labels = {
        "topic": "话题词",
        "official": "指定术语",
        "dictionary": "词典",
        "completion": "三字补全",
        "pairs": "搭配",
        "rare": "少量匹配",
    }
    summary = ["以下候选供逐行核对。位置从 1 开始，重叠的字只计一次。", ""]
    for row, matrix in zip(lines, matrices, strict=True):
        slots = [slot["chars"] for slot in row["slots"]]
        matches = []
        for word, frequency in units.items():
            if len(word) < 2 or any(c not in index for c in word):
                continue
            for pos in range(len(slots) - len(word) + 1):
                if all(c in slots[pos + j] for j, c in enumerate(word)):
                    score = round(
                        float(sum(matrix[pos + j, index[c]] for j, c in enumerate(word))), 2
                    )
                    matches.append(
                        dict(
                            word=word,
                            position=pos + 1,
                            score=score,
                            frequency=frequency,
                            official=word in official,
                        )
                    )
        matches.sort(
            key=lambda x: (
                x["score"] - math.log1p(x["frequency"]) - 2 * x["official"] - len(x["word"]) * 1.8
            )
        )
        summary.append(f"第{row['id']}行（{len(slots)}字）")
        record = dict(
            id=row["id"], slots=[s[:slot_limit] for s in slots], matches=matches, groups=[]
        )
        if style == "game":
            spans = defaultdict(list)
            for span in row["spans"]:
                if span["length"] <= 3:
                    spans[span["position"]].extend(span["words"][:span_words])
            for pos, slot in enumerate(slots, 1):
                eligible = [
                    m
                    for m in matches
                    if m["position"] == pos and (m["word"] in dictionary or m["official"])
                ]
                group = dict(
                    position=pos,
                    official=[m["word"] for m in eligible if m["official"]],
                    topic=[m["word"] for m in eligible][:game_words],
                    dictionary=spans[pos],
                )
                record["groups"].append(group)
                summary.append(f"  第{pos}位 {slot[:slot_limit]}")
                for label in ("official", "topic", "dictionary"):
                    if group[label]:
                        summary.append(f"    {labels[label]} {' '.join(group[label])}")
        elif style == "fill":
            summary.append("  " + " / ".join(slot[:slot_limit] for slot in slots))
            for pos, slot in enumerate(slots[:-1]):
                groups = []
                words = [
                    m["word"]
                    for m in matches
                    if m["position"] == pos + 1 and m["word"] in dictionary
                ][:fill_topic_words]
                groups.append((None, "topic", words))
                if pos + 2 < len(slots):
                    for first in slot[:fill_ends]:
                        for last in slots[pos + 2][:fill_ends]:
                            options = [
                                first + middle + last
                                for middle in slots[pos + 1]
                                if first + middle + last in dictionary
                            ]
                            words = sorted(options, key=lambda word: -dictionary[word])[
                                :fill_triple_words
                            ]
                            groups.append((3, "completion", words))
                for last in slots[pos + 1][:fill_ends]:
                    words = [
                        first + last for first in slot[:fill_pair_top] if first + last in dictionary
                    ]
                    groups.append((2, "pairs", words))
                for length, kind, words in groups:
                    if words:
                        record["groups"].append(
                            dict(position=pos + 1, length=length, kind=kind, words=words)
                        )
                        extent = f"{length}字" if length is not None else ""
                        summary.append(f"  第{pos + 1}位起{extent}{labels[kind]} {' '.join(words)}")
        else:
            for pos, slot in enumerate(slots, 1):
                summary.append(f"  第{pos}位 {slot[:slot_limit]}")
            for span in row["spans"]:
                pos, n = span["position"] - 1, span["length"]
                if n > 4:
                    continue
                groups = []
                if span["count"] <= 3 and n <= 3:
                    groups.append(("rare", span["words"]))
                elif n <= 3:
                    if n == 2:
                        words = [
                            a + b
                            for a in slots[pos][:pair_top]
                            for b in slots[pos + 1][:pair_top]
                            if a + b in dictionary
                        ]
                        groups.append(("pairs", words))
                    else:
                        words = []
                        for a in slots[pos][:triple_top]:
                            for c in slots[pos + 2][:triple_top]:
                                options = [
                                    a + b + c for b in slots[pos + 1] if a + b + c in dictionary
                                ]
                                words.extend(
                                    sorted(options, key=lambda w: -dictionary[w])[:triple_words]
                                )
                        groups.append(("completion", words))
                    if pos == 0 or pos + n == len(slots):
                        words = [
                            m["word"]
                            for m in matches
                            if m["word"] in dictionary
                            and m["position"] == pos + 1
                            and len(m["word"]) == n
                        ][:topic_words]
                        groups.append(("topic", words))
                for kind, words in groups:
                    if words:
                        record["groups"].append(
                            dict(position=pos + 1, length=n, kind=kind, words=words)
                        )
                        summary.append(f"  第{pos + 1}位起{n}字{labels[kind]} {' '.join(words)}")
        summary.append("")
        output.append(record)
    fresh(out)
    write_json(
        out / "links.json",
        dict(
            style=style,
            lines=output,
            inputs={
                "clues": digest(folder / "clues.json"),
                "scores": digest(folder / "scores.npz"),
                "dictionary": [digest(p) for p in dictionaries],
                "topic": [digest(p) for p in topic],
                "topic_counts": [digest(p) for p in topic_counts],
                "terms": [digest(p) for p in terms],
            },
            limits=dict(
                slot=slot_limit,
                game_words=game_words,
                span_words=span_words,
                pair_top=pair_top,
                triple_top=triple_top,
                triple_words=triple_words,
                topic_words=topic_words,
                fill_topic_words=fill_topic_words,
                fill_ends=fill_ends,
                fill_triple_words=fill_triple_words,
                fill_pair_top=fill_pair_top,
            ),
        ),
    )
    (out / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory containing clues.json and scores.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--dictionary", dest="dictionaries", action="append", type=Path, required=True
    )
    parser.add_argument("--topic", action="append", type=Path, default=[])
    parser.add_argument("--topic-counts", action="append", type=Path, default=[])
    parser.add_argument(
        "--terms", action="append", type=Path, default=[], help="official terms, one per line"
    )
    parser.add_argument("--style", choices=("game", "connections", "fill"), default="game")
    for name, default in (
        ("slot-limit", None),
        ("game-words", 18),
        ("span-words", 7),
        ("pair-top", 24),
        ("triple-top", 6),
        ("triple-words", 8),
        ("topic-words", 25),
        ("fill-topic-words", 15),
        ("fill-ends", 2),
        ("fill-triple-words", 12),
        ("fill-pair-top", 32),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    build(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
