"""Compare local edits suggested by alternate point-sampling layouts."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def model_files(folder):
    """Record local top-level weight, config, and tokenizer files, excluding run logs."""
    hashes = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix in {
            ".json",
            ".safetensors",
            ".bin",
            ".txt",
            ".model",
            ".tiktoken",
        }:
            with path.open("rb") as source:
                hashes[path.name] = hashlib.file_digest(source, "sha256").hexdigest()
    return hashes


def score_stream():
    # A separate Python installation may contain only the optional language model stack.
    from rerank_local import LocalCausalScorer

    args = json.load(sys.stdin)
    model = LocalCausalScorer(Path(args["model"]), args["batch_size"], args["threads"])
    scores = [model(texts, context) for texts, context in args["batches"]]
    info = dict(
        model=Path(args["model"]).name,
        files_sha256=model_files(Path(args["model"])),
        threads=args["threads"],
        batch_size=args["batch_size"],
        torch=model.torch_version,
        transformers=model.transformers_version,
    )
    json.dump([scores, info], sys.stdout, allow_nan=False)


def local_scorer(args):
    def score(batches):
        payload = dict(
            model=str(args.model.resolve()),
            threads=args.threads,
            batch_size=args.batch_size,
            batches=batches,
        )
        result = subprocess.run(
            [args.model_python, str(Path(__file__).resolve()), "--score-stream"],
            input=json.dumps(payload, allow_nan=False),
            stdout=subprocess.PIPE,
            encoding="utf-8",
            check=True,
        )
        return json.loads(result.stdout)

    return score


def main(argv=None):
    from mosaiclab.layout_review import run

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path, help="mosaiclab.layouts 的输出目录")
    parser.add_argument("prediction", type=Path, help="基于第一套排版的单图预测 JSON")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-python", default=sys.executable)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=float, default=21.0)
    parser.add_argument("--max-cost", type=float, default=5.0)
    parser.add_argument("--context-chars", type=int, default=90)
    parser.add_argument("--margin", type=float, default=4.0)
    args = parser.parse_args(argv)
    if not args.model.is_dir() or args.threads < 1 or args.batch_size < 1:
        parser.error("需要本地模型目录，线程数和批量须为正数")

    run(
        args.folder,
        args.prediction,
        args.out,
        local_scorer(args),
        limit=args.limit,
        max_cost=args.max_cost,
        context_chars=args.context_chars,
        margin=args.margin,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--score-stream"]:
        score_stream()
    else:
        main()
