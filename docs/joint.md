# 同时推断文字与字宽

同一行里，“i”“8”和汉字占用不同宽度。等分一行会把后面的字错开。均值马赛克还有一个难点，常有一列色块同时包含两个字的笔画。联合搜索会等到邻字加入后再结算该列的误差。

## 从打码图开始

需要带 FreeType 接口的安装环境，使用自己有权处理的图片与字体。在项目目录运行。

```bash
python -m pip install -e '.[points]'
mosaiclab prepare private/input.png --font private/font.ttc --size 32 \
  --mode mean --charset-file private/alphabet.txt --out runs/layout
mosaiclab view runs/layout/editor.html
```

框出正文行并确认字数。混排请在字表中放入数字、拉丁字母和可能的标点。把编辑器导出的文件保存成 runs/layout/job.json，再加入 joint 字段。例如下列设置适用于一类深灰底白字排版，需在自己的样本上标定。

```json
{
  "joint": {
    "size": 32, "advance": 32.083333, "baseline": 27,
    "offsets": [0.5, 1.0, 1.75, 2.25], "phases": 4,
    "gamma": 0.445, "sigma": 0.036, "beam": 48
  }
}
```

```bash
mosaiclab grid runs/layout/job.json
mosaiclab joint runs/layout/job.json --k 20 --out runs/search
mosaiclab substitute runs/layout/job.json runs/search/joint.json --limit 10 --out runs/swap
```

joint 读取行框和字数。手工给的 shape 和 edges 只在原有 run 路径使用。联合搜索支持 mean 与 point。整数格点可以指定或自动估计，原始画布与手机 JPEG 的映射仍用 [samples 模式](points.md)。指定 --corpus 或 --legacy-lm 可在搜索中使用本地二元模型。默认不使用二元模型，仍有字符类别与排版先验。

## 逐项标定

可在顶层和单行的 joint 对象设置参数，单行值优先。颜色 bg、fg 和字体集合索引 font_index 沿用任务的原字段。必要时应提供多个任务对比。

| 参数 | 如何使用 |
|---|---|
| size、advance | 前者是字形的渲染字号，后者是全角字的前进距离。可以为小数。其他字的前进距离按字体比例换算 |
| baseline、offsets | 基线相对行框上边的整数像素。offsets 是首字相对左边界的候选偏移列表，分别搜索后合并 |
| phases、hint | 横向亚像素分辨率，默认 4。hint 可选 none、light、normal |
| gamma、gain | 模板墨量先取 gamma 次幂再乘 gain。两者均在取样前应用 |
| punctuation、gap | 可选的全角标点左右移位，和数字或拉丁字母前允许出现的额外空隙像素数。空隙不算输出字符 |
| sigma | 归一化像素误差的尺度，越小越重视图像。不能直接套用 run 的误差上限 |
| border | 0 到 1。部分首尾列被气泡描边污染时，降低这两列平均亮度的权重，保留垂直方向的明暗变化 |
| beam、progress | 每步保留的路径数量，以及未完成路径的前进奖励。奖励只影响剪枝。保留路径越多越慢 |
| width_sigma、slack | 终点偏差的软惩罚尺度和过短路径的容忍量，单位是字号 |
| lm_weight、category_weight、run_bonus | 本地二元模型、字符类别和同类字符连续出现时的权重。中文类别先验会影响非中文行 |

joint 对每个保留的起点遍历字表，排除字体缺字和字宽超出当前模拟范围的字符。它主要面向横排中英文，默认假设单字前进距离约为 0.15 到 1.06 个字号。字形超出本字字框的部分会被截断。单点坐标取格子左上角，不能直接套到中心点或插值重采样。搜索使用有限宽度，可能在中途剪掉正确路径，也可能没有完整路径。整句代价不能解释为正确概率。

## 输出与复核

如已用语言模型选择整句，可以给 substitute 指定 `--prediction runs/ranked/prediction.json`，此时从保留的候选中选择与预测一致的布局。任意改写的文本无法直接使用。加 `--sensitivity 0.05` 可以标出对墨量敏感的字。详见 [组合运行与单点预估字宽](pipeline.md)。


- joint.json 保留每行的参数、整句代价、推定字位横坐标 x 和额外间距出现的下标 spaced。x 是相对整张图的像素坐标，spaced 从 0 开始。prediction.json 是行号到首选句子的映射。
- 有彩色符号时可在任务顶层设置 emoji_font，提供本机 Noto Color Emoji 的字体文件。适合中性气泡，要求整图零点网格。程序在高饱和度的小区域枚举字体中的单码点，用各色块的通道差比较。monochrome.json 保存未替换前的文字，joint.json 中的 symbols 保存替换候选。该功能假定 109 像素的字体位图规格，不覆盖跨平台差异和多个码点组成的符号。彩色贴纸也会误触发。
- substitute 锁定联合搜索的首选排版和相邻字，减去目标字的墨量，再逐个加入宽度相近的候选。输出的 deltas.npz 含筛选前的误差增量。substitutions.json 保留不超过门槛的全部字，position 从 1 开始。--tolerance 控制候选前进距离的最大差，默认 0.5 像素。它不能独立校正错位或用于证明唯一解。彩色符号仍看 symbols。
- 可把数条相邻消息的候选、替换表和标点提示交给本地模型复核。也可用[本地语言模型重排](rerank.md)。先保存首选，再独立保存每一次复核结果，分别计分。

## 分组评测

把所有图片的 prediction.json 分别放在图片 ID 对应的键下。每份文件都是两层对象，例如 `{"a":{"1":"去图书馆","2":"几点"}}`。旧基线也使用同一格式。多行通知按行计分。输出包含全量原文，请只存放于本地私有目录。

```bash
python scripts/regression.py private/references.json private/predictions.json \
  --baseline private/previous.json --html private/review.html --out private/scores.json
mosaiclab view private/review.html
```

可选 --config 参数指定分组。如下示例定义两组，并把两份正文相同的变体标为重复。重复声明本身不会删分，要在单独的组中明确选择去重样本。

```json
{"groups":{"all":{"a":["1","2"],"b":["1","2"]},"unique":{"a":["1","2"]}},"duplicates":[["a","b"]]}
```
