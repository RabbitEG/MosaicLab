"""Decode a clues directory with a local causal model and no topic or example prompt."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rerank_local import LocalCausalScorer  # noqa: E402

from mosaiclab.constrained import AlphabetTokens, decode, restricted_cost  # noqa: E402
from mosaiclab.links import load_clues  # noqa: E402
from mosaiclab.workflow import digest, fresh, read_json, write_json  # noqa: E402


class LocalTokens:
    def __init__(self, model, threads, batch=8, *, chat=False):
        if threads < 1 or batch < 1:
            raise ValueError("batch and thread counts must be positive")
        engine = LocalCausalScorer(model, batch, threads)
        self.engine = engine
        t = engine.tokenizer
        self.chat = chat
        self.start = t.encode("中文聊天记录：\n" if chat else "\n", add_special_tokens=False)
        if not self.start:
            raise ValueError("model tokenizer cannot encode a newline")
        special = set(t.all_special_ids)
        self.decoded = [
            word if i not in special and "\ufffd" not in word else ""
            for i, word in enumerate(
                t.batch_decode(
                    [[i] for i in range(len(t))],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            )
        ]
        self.model_files = {
            str(f.relative_to(model)): digest(f)
            for f in sorted(model.rglob("*"))
            if f.is_file()
            and f.suffix in {".json", ".safetensors", ".model", ".txt", ".bin", ".tiktoken"}
        }

    def __call__(self, prefixes, legal):
        torch = self.engine.torch
        model = self.engine.model
        step = self.engine.batch_size
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(prefixes), step):
                sequences = [self.start + list(prefix) for prefix in prefixes[i : i + step]]
                lengths = torch.tensor([len(s) for s in sequences])
                padded = torch.zeros((len(sequences), int(lengths.max())), dtype=torch.long)
                mask = torch.zeros_like(padded)
                for j, s in enumerate(sequences):
                    padded[j, : len(s)] = torch.tensor(s)
                    mask[j, : len(s)] = 1
                logits = model(input_ids=padded, attention_mask=mask, use_cache=False).logits
                final = logits[torch.arange(len(sequences)), lengths - 1, :]
                chunks.append(final.log_softmax(-1)[:, legal].cpu().numpy())
        return np.concatenate(chunks, axis=0)


def run(folder, out, scorer, *, beam=8, weight=1.0, max_chars=6, max_length=0):
    if type(max_length) is not int or max_length < 0:
        raise ValueError("invalid length")
    if type(beam) is not int or beam < 1 or not math.isfinite(weight) or weight < 0:
        raise ValueError("invalid beam width or weight")
    meta = read_json(folder / "clues.json")
    lines, chars, matrices = load_clues(folder)
    tokens = AlphabetTokens(chars, scorer.decoded, max_chars)
    results = {}
    audit = []
    for row, matrix in zip(lines, matrices, strict=True):
        if max_length and len(row["slots"]) > max_length:
            paths = []
            reason = "length_limit"
        else:
            paths = decode(
                restricted_cost(row, chars, matrix), tokens, scorer, beam=beam, weight=weight
            )
            reason = "proposed" if paths else "no_complete_path"
        # The file is a proposal, never a silent change to a frozen prediction.
        results[row["id"]] = [path.text for path in paths]
        audit.append(
            dict(
                id=row["id"],
                reason=reason,
                paths=[
                    dict(
                        text=path.text,
                        token_ids=list(path.tokens),
                        image_penalty=path.visual,
                        log_probability=path.language,
                        total=path.total(weight),
                    )
                    for path in paths
                ],
            )
        )
    fresh(out)
    write_json(out / "proposals.json", results)
    write_json(
        out / "audit.json",
        dict(
            clues=digest(folder / "clues.json"),
            scores=digest(folder / "scores.npz"),
            source_inputs=meta.get("inputs", {}),
            model_files=scorer.model_files,
            chat=getattr(scorer, "chat", False),
            beam=beam,
            weight=weight,
            max_chars=max_chars,
            max_length=max_length,
            lines=audit,
        ),
    )
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--beam", type=int, default=8)
    p.add_argument("--weight", type=float, default=1.0)
    p.add_argument("--max-chars", type=int, default=6)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--chat", action="store_true", help="use a generic Chinese chat prefix")
    a = p.parse_args(argv)
    run(
        a.folder,
        a.out,
        LocalTokens(a.model, a.threads, chat=a.chat),
        beam=a.beam,
        weight=a.weight,
        max_chars=a.max_chars,
        max_length=a.max_length,
    )


if __name__ == "__main__":
    main()
