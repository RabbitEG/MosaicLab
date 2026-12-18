"""Check local edits from three review replies against same-image context."""

import argparse
import sys
from pathlib import Path

from layout_review import local_scorer

from mosaiclab.card_rerank import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path, help="保留机器首选的卡片目录")
    parser.add_argument("reply", type=Path, nargs=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-python", default=sys.executable)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--margin", type=float, default=4.0)
    parser.add_argument(
        "--guard-edits", action="store_true", help="要求每字平均增益和领先第二名的分差都达标"
    )
    args = parser.parse_args(argv)
    if not args.model.is_dir() or args.threads < 1 or args.batch_size < 1:
        parser.error("需要本地模型目录，线程数和批量须为正数")
    run(
        args.folder,
        args.reply,
        args.out,
        local_scorer(args),
        margin=args.margin,
        guard_edits=args.guard_edits,
    )


if __name__ == "__main__":
    main()
