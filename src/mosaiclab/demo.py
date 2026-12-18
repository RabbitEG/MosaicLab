"""A fully local positive control with an original synthetic text fixture."""

import string
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .editor import render_editor
from .evaluate import evaluate
from .workflow import export, find_grid, fresh, measure, rank, write_json


def dejavu_font(*, mono=False):
    """Locate the same DejaVu face on common Linux distributions."""
    name = "DejaVuSansMono.ttf" if mono else "DejaVuSans.ttf"
    for base in ("/usr/share/fonts/dejavu", "/usr/share/fonts/truetype/dejavu"):
        path = Path(base) / name
        if path.is_file():
            return path
    return None


def demo_font():
    choices = [
        ("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc", 2),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
        ("C:/Windows/Fonts/msyh.ttc", 0),
        ("/System/Library/Fonts/PingFang.ttc", 0),
        (dejavu_font(mono=True), 0),
        ("/System/Library/Fonts/Menlo.ttc", 0),
        ("C:/Windows/Fonts/consola.ttf", 0),
    ]
    for path, index in choices:
        if path is not None and Path(path).is_file():
            return Path(path), index
    raise ValueError("未发现演示字体，请用 --font 指定本地 TTF 或 TTC 文件")


def demo(out: Path, font_path: Path | None = None, index=0):
    if font_path is None:
        font_path, index = demo_font()
    font_path = font_path.resolve(strict=True)
    size = 32
    face = ImageFont.truetype(str(font_path), size, index=index)
    chinese = bytes(face.getmask("日")) != bytes(face.getmask("晴"))
    texts = ["明天一起去看海", "下午三点见"] if chinese else ["MEETME", "ATFIVE"]
    chars = (
        "一二三四五六七八九十上下左右中早晚东西南北明日昨今夜天月太阳山水花海风雨雪"
        "去来走跑看听说笑问答点见时分秒打球书公园火车站门家里有你我他她们好要不想吃"
        "面饭还在的得地为是带着把了个这那边和从到吧对外可出回起睡开大很下次午后路过"
        if chinese
        else string.ascii_uppercase
    )
    # Construct the fixture on a full-image grid with a nonzero offset.
    step, ox, oy = 8, 3, 5
    canvas = Image.new("L", (320, 176), 255)
    lines = []
    for i, text in enumerate(texts):
        x, y = ox + 32, oy + 24 + i * 80
        lines.append(
            {"id": str(i + 1), "box": [x, y, x + size * len(text), y + size], "count": len(text)}
        )
        for pos, c in enumerate(text):
            cell = Image.new("L", (size, size), 255)
            ImageDraw.Draw(cell).text((0, round(size * 0.86)), c, anchor="ls", font=face, fill=0)
            canvas.paste(cell, (x + pos * size, y))
    a = np.asarray(canvas).copy()
    h, w = (a.shape[0] - oy) // step, (a.shape[1] - ox) // step
    body = a[oy : oy + h * step, ox : ox + w * step]
    cells = body.reshape(h, step, w, step).mean((1, 3)).round()
    body[:] = cells.repeat(step, 0).repeat(step, 1)
    masked = Image.fromarray(a).convert("RGB")
    grid = find_grid(masked, lines)
    if (grid["step"], grid["origin"]) != (step, [ox, oy]):
        raise ValueError("合成样本网格检测失败，请核对字体")
    job = dict(
        name="合成文本 · 已知排版",
        image="input.png",
        font=str(font_path),
        font_index=index,
        size=size,
        mode="mean",
        bg=255,
        fg=0,
        grid={"step": grid["step"], "origin": grid["origin"]},
        limit=24,
        scale=10,
        shift=0,
        charset="".join(dict.fromkeys(chars)),
        lines=lines,
    )
    fresh(out)
    masked.save(out / "input.png")
    write_json(out / "grid.json", grid)
    write_json(out / "job.json", job)
    (out / "editor.html").write_text(render_editor(masked, job), encoding="utf-8")
    meta, errors = measure(out / "job.json")
    result = rank(meta, errors)
    export(out / "run", meta, errors, result)
    write_json(out / "truth.json", {str(i + 1): s for i, s in enumerate(texts)})
    scores = evaluate(out / "run", out / "truth.json", out / "eval")
    print("合成回路自检，使用相同渲染器、已知字数与小字表。")
    print(
        f"网格 {grid['step']} px，起点 {grid['origin']}，首选整句命中 {scores['top1']}/{scores['lines']}"
    )
    print(out / "eval/comparison.html")
