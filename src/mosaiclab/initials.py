"""Pinyin-initial voting and conservative abbreviation proposals.

Dictionary files are parsed as plain text; YAML directives are never executed.
"""

import re
import unicodedata
from collections import Counter
from pathlib import Path

_ABBREVIATION = re.compile(r"[a-zA-Z]{3,}")
_PINYIN = re.compile(r"[a-z]+[0-9]?")


def _is_han(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2FA1F
        or 0x30000 <= code <= 0x323AF
    )


def _initial(syllable: str) -> str | None:
    # Decomposition also accepts tone-marked pinyin and ü without guessing the
    # pronunciation; tone digits have no effect on the initial.
    normalized = unicodedata.normalize("NFD", syllable.lower())
    plain = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    return plain[0] if _PINYIN.fullmatch(plain) else None


def read_initials(path: Path) -> dict[str, str]:
    """Vote once per character occurrence in each aligned Rime dictionary entry.

    Frequencies are deliberately ignored. Non-Han words, malformed syllables,
    comments, headers, and rows without one syllable per Han character are skipped.
    In a tie, the first encountered initial wins.
    """
    votes: dict[str, Counter[str]] = {}
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            columns = line.rstrip("\r\n").split("\t")
            if len(columns) < 2:
                continue
            word = columns[0].strip()
            syllables = columns[1].split()
            if not word or not all(_is_han(c) for c in word) or len(syllables) != len(word):
                continue
            initials = [_initial(syllable) for syllable in syllables]
            if any(initial is None for initial in initials):
                continue
            for char, initial in zip(word, initials, strict=True):
                votes.setdefault(char, Counter())[initial] += 1
    return {char: max(counts, key=counts.get) for char, counts in votes.items()}


def _han_runs(text: str):
    start = None
    for index, char in enumerate(text):
        if _is_han(char):
            if start is None:
                start = index
        elif start is not None:
            yield text[start:index]
            start = None
    if start is not None:
        yield text[start:]


def propose_initials(text: str, others: list[str], initials: dict) -> list[dict]:
    """Suggest one-letter corrections, supported by Han windows in other rows.

    Iterate abbreviation segments, other rows, then Han windows in source order.
    Proposals retain the case pattern of the original segment; positions are
    one-based Unicode string indices. Duplicate full strings keep their first source.
    """
    proposals = []
    seen = set()
    for match in _ABBREVIATION.finditer(text):
        old = match.group()
        width = len(old)
        for row in others:
            for run in _han_runs(row):
                for start in range(len(run) - width + 1):
                    phrase = run[start : start + width]
                    letters = [initials.get(char) for char in phrase]
                    if any(
                        not isinstance(c, str) or len(c) != 1 or not c.isascii() or not c.isalpha()
                        for c in letters
                    ):
                        continue
                    expected = "".join(letters).lower()
                    if sum(a != b for a, b in zip(old.lower(), expected, strict=True)) != 1:
                        continue
                    replacement = "".join(
                        new.upper() if original.isupper() else new
                        for original, new in zip(old, expected, strict=True)
                    )
                    candidate = text[: match.start()] + replacement + text[match.end() :]
                    if candidate not in seen:
                        seen.add(candidate)
                        proposals.append(
                            {"text": candidate, "position": match.start() + 1, "phrase": phrase}
                        )
    return proposals
