"""Export portable model review cards from clue scores and optional layout paths."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .layouts import load as load_layouts
from .links import load_clues
from .workflow import digest, fresh, read_json, write_json

CHECKER = '''\
"""Query or check the cards in this folder; requires only Python's standard library."""
import json
import sys
from pathlib import Path

cards = json.loads((Path(__file__).resolve().parent / "cards.json").read_text(encoding="utf-8"))


def check(id, text):
    rows = cards[str(id)]
    if len(text) != len(rows["base"]):
        return f"want length {len(rows['base'])}, got {len(text)}"
    result = []
    for path in rows["paths"]:
        errors, miss = [], []
        for i, ((chars, scores), c) in enumerate(zip(path["slots"], text), 1):
            j = chars.find(c)
            if j < 0:
                miss.append(str(i) + c)
                errors.append(None)
            else:
                errors.append(scores[j])
        result.append((path["path"], miss, errors))
    return result


def show(id, n=20):
    r = cards[str(id)]
    print(id, r["base"])
    for x in r["paths"]:
        print("P" + str(x["path"]), x["cost"], x["raw"])
        for pos, (s, v) in enumerate(x["slots"], 1):
            if x != r["paths"][0] and s == r["paths"][0]["slots"][pos - 1][0]:
                continue
            print(pos, s[:n])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for k, v in cards.items():
            print(k, v["base"], len(v["paths"]))
    elif len(sys.argv) == 2:
        show(sys.argv[1])
    elif sys.argv[2] == "--top":
        if len(sys.argv) != 4 or not sys.argv[3].isdecimal() or int(sys.argv[3]) < 1:
            raise SystemExit("usage: python check.py ID --top N")
        show(sys.argv[1], int(sys.argv[3]))
    else:
        for arg in sys.argv[2:]:
            print(arg, check(sys.argv[1], arg))
'''


def _joint_provenance(folder, clues, layout):
    """Check an available source substitutions file by its recorded hash."""
    wanted = clues["inputs"].get("substitutions.json")
    if not wanted:
        raise ValueError("layout cards require substitution clues")
    options = (
        folder / "substitutions.json",
        folder.parent / "substitutions.json",
        folder.parent / "substitute" / "substitutions.json",
        folder.parent / "reading" / "substitute" / "substitutions.json",
    )
    for path in options:
        if path.is_file() and digest(path) == wanted:
            sub = read_json(path)
            if sub.get("joint_sha256") != layout["inputs"]["joint"]["sha256"]:
                raise ValueError("clues and layouts use different joint measurements")
            return {"status": "verified", "substitutions_sha256": wanted}
    return {"status": "unavailable", "substitutions_sha256": wanted}


def export(folder, prediction, out, *, layouts=None, limit=21, max_cost=6, hide_text=False):
    """Write cards and a standalone query helper, preserving score order."""
    folder, prediction, out = map(Path, (folder, prediction, out))
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
        for v in (limit, max_cost)
    ):
        raise ValueError("limit and max_cost must be finite and nonnegative")
    clues = read_json(folder / "clues.json")
    inputs = clues.get("inputs", {})
    if any(inputs.get(key) for key in ("topic", "topic_counts", "dictionary", "terms")):
        raise ValueError("clues must not use topic or dictionary inputs")
    if clues.get("scores_sha256") != digest(folder / "scores.npz"):
        raise ValueError("clues scores hash mismatch")
    rows, chars, arrays = load_clues(folder)
    texts = read_json(prediction)
    if not isinstance(texts, dict) or set(texts) != {row["id"] for row in rows}:
        raise ValueError("prediction IDs do not match clues")
    for row in rows:
        if not isinstance(texts[row["id"]], str) or len(texts[row["id"]]) != len(row["slots"]):
            raise ValueError("prediction length does not match clues")
    with np.load(folder / "scores.npz", allow_pickle=False) as data:
        prior = np.asarray(data["log_freq"], dtype=float)
    if prior.shape != (len(chars),) or not np.isfinite(prior).all():
        raise ValueError("invalid character prior")
    provenance = None
    meta = matrices = None
    if layouts is not None:
        layouts = Path(layouts)
        if clues.get("mode") != "substitute":
            raise ValueError("layout cards require substitute mode")
        meta, matrices = load_layouts(layouts)
        if meta["charset"] != chars or len(meta["lines"]) != len(rows):
            raise ValueError("layout charset or line count differs from clues")
        for row, line, matrix, original in zip(rows, meta["lines"], matrices, arrays, strict=True):
            if row["id"] != line["id"] or len(row["slots"]) != line["count"]:
                raise ValueError("layout IDs or lengths differ from clues")
            if (matrix < 0).any():
                raise ValueError("layout scores must be nonnegative")
            if len(matrix) == 0 or not np.array_equal(matrix[0], original):
                raise ValueError("first layout matrix differs from clues")
        provenance = _joint_provenance(folder, clues, meta)
    cards = {}
    for i, row in enumerate(rows):
        base = texts[row["id"]]
        if meta is None:
            paths, scores = [{"text": base, "cost": 0}], arrays[i][None]
        else:
            paths, scores = meta["lines"][i]["candidates"], matrices[i]
        items = []
        for q, (path, matrix) in enumerate(zip(paths, scores, strict=True)):
            if path["cost"] - paths[0]["cost"] > max_cost:
                continue
            slots = []
            for j, values in enumerate(matrix):
                if meta is None:
                    letters = row["slots"][j]["chars"]
                    indexes = [chars.index(c) for c in letters]
                else:
                    indexes = np.where(values <= limit)[0]
                    indexes = indexes[
                        np.argsort(
                            3 * np.log1p(values[indexes] / 3) - 0.9 * prior[indexes], kind="stable"
                        )
                    ]
                    letters = "".join(chars[u] for u in indexes)
                slots.append([letters, [round(float(v), 3) for v in values[indexes]]])
            items.append(
                dict(
                    path=q + 1,
                    cost=round(path["cost"] - paths[0]["cost"], 3),
                    raw=path["text"],
                    slots=slots,
                )
            )
        cards[row["id"]] = {"base": base, "paths": items}
    if hide_text:
        for card in cards.values():
            card["base"] = "□" * len(card["base"])
            for item in card["paths"]:
                item["raw"] = card["base"]
    fresh(out)
    with (out / "short.txt").open("w", encoding="utf-8") as stream:
        for key, card in cards.items():
            print("行", key, "一共", len(card["base"]), "个字", card["base"], file=stream)
            for position, (letters, _) in enumerate(card["paths"][0]["slots"], 1):
                print(
                    position, " ".join([letters[:10], letters[10:35], letters[35:70]]), file=stream
                )
    (out / "cards.json").write_text(
        json.dumps(cards, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    if not hide_text:
        write_json(out / "prediction.json", texts)
    (out / "check.py").write_text(CHECKER, encoding="utf-8")
    audit = {
        "inputs": {
            "clues": digest(folder / "clues.json"),
            "scores": digest(folder / "scores.npz"),
            "prediction": digest(prediction),
        },
        "layout_provenance": provenance,
        "limit": limit if layouts is not None else None,
        "hide_text": hide_text,
        "max_cost": max_cost,
        "outputs": {
            name: digest(out / name)
            for name in ("cards.json", "prediction.json", "check.py", "short.txt")
            if name != "prediction.json" or not hide_text
        },
    }
    if layouts is not None:
        audit["inputs"].update(
            layouts=digest(layouts / "layouts.json"), layout_scores=digest(layouts / "scores.npz")
        )
    write_json(out / "audit.json", audit)
    return cards


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--layouts", type=Path)
    parser.add_argument("--limit", type=float, default=21)
    parser.add_argument("--max-cost", type=float, default=6)
    parser.add_argument(
        "--hide-text",
        action="store_true",
        help="omit all starting predictions from the reviewer packet",
    )
    parser.add_argument("--out", type=Path, required=True)
    export(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
