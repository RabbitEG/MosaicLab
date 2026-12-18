# MosaicLab

一套可在本地复查的马赛克文字实验工具。给一张打码截图，标出文字行和估计字数，就能查看每个位置有哪些字符合观测、哪些整句能拼出来，以及模型的提议在哪一位被排除。

**先检查原字是否还在表里，再看语言模型排第几。** 同一组色块可以对应很多句话。零误差只表示当前模拟条件一致，唯一候选也可能是错字。适合用自己有权处理的样本研究信息损失与遮挡效果。

## 快速开始

需要 Python 3.11 或更高版本。以下为 Linux / macOS 命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
mosaiclab demo --out runs/demo
mosaiclab view runs/demo/eval/comparison.html
```

点击终端打印的本地链接。使用 VS Code Remote SSH 时，可在「端口」面板转发 8766，再用「打开集成浏览器」粘贴完整链接。按 Ctrl+C 关闭。也可以直接双击下载好的 HTML。页面内嵌了所需数据，预览服务只提供指定的一页。

演示会自动查找常见中英文字体。找不到时可在 demo 后加 `--font /path/to/font.ttf`，字体集合还可加 `--font-index 0`。演示使用自生成的文字和已知排版，目的是验证安装与流程。重新实验时使用新的空输出目录，避免混入旧结果。

## 运行一套完整流程

已有一张配置好的截图时，也可用 [单张截图流程](docs/single_image.md) 自动选择处理分支并导出候选。先安装下方的 points 依赖，然后运行。

```bash
python scripts/single_image.py runs/first/job.json --out runs/single
```

准备好行框配置后，在源码根目录运行下列命令。示例使用联合搜索，需要先安装 FreeType 支持。详见 [完整流程与各步输出](docs/pipeline.md)。

```bash
python -m pip install -e '.[points]'
python scripts/pipeline.py runs/first/job.json --out runs/reading --sensitivity 0.05
```

最后的文本在 prediction.json。review.json 标记墨量稍变就会换字或有并列第一的位置。固定字位和手机 samples 任务请省略 sensitivity。可选 [整句重排](docs/rerank.md) 和 [逐字校对](docs/masked.md)，模型均在本机运行。

### 把字表交给模型，再检查它的答案

对于已经标好取样点的黑字白底短句，可以做[亚像素复核](docs/phase.md)。每格保存全字表代价，另列高排名候选和相邻字搭配。

没有话题线索时，可在单图流程后使用[多套排版和逐字复核](docs/layouts.md)。每条排版分别保留所有过线字，支持本地模型自动切换排版、隐藏首选后独立推断、检查整句能否沿同一条路径拼出。

相邻几个字一起错时，可用[连续片段复核](docs/spans.md)。程序在同一张图的逐位候选中尝试整段替换，结合两个本地模型和图像代价筛选，保留每轮改动与备选。无需提供话题或额外模型回复。

用 [逐位字表与整句复核](docs/clues.md) 导出完整的过线字表、按位置排列的词和给模型阅读的摘要。对于上面的混排任务，可以直接运行以下命令。固定字位任务将 substitute 换成 fixed。

```bash
python -m mosaiclab.clues runs/reading/substitute --out runs/clues \
  --prediction runs/reading/prediction.json
```

有词库时加 `--dictionary private/words.txt`。先看 summary.txt，再到 clues.json 查完整候选。多份模型提案可以按整句或逐字核对。每一步保留原预测和修改依据。

短句有多种读法时，按[先拼词，再复核整句](docs/fill.md)生成带空位的词组提示和打乱顺序的复核表。对字母缩写及标点引起的错位，可重新排版后比较整行像素。

## 选择识别方法

- 文字含数字、日期或英文时，优先试 [联合排版与文字搜索](docs/joint.md)。用 joint 推断字宽，再用 substitute 查每个位置的替代字。需要额外安装 `python -m pip install -e '.[points]'`。
- 中文通知含日期和时间可用 [日程字段搜索](docs/pipeline.md#通知中的日期和时间)。一张图中有[重复短语](docs/notice.md)时，可让模型结合多处观测校字。单点图还可用外部词表，或[逐行检查模型提议](docs/pipeline.md#单独验证模型提议)。
- 已知字位时，可按下文用 run 保留筛选前的完整误差，配合 rank 重排。已有本地专名词表时还可使用 [terms](docs/points.md)。
- [整句模型重排](docs/rerank.md) 和 [全样本回测](docs/experiments.md) 分开记录图像与语言带来的变化。用 [逐位回归对比](docs/regression.md) 检查本次改对和改错了哪些字。粗格单点的整句准确率仍然很低。
- 手机图还可尝试 [逐点灰度混合排序](docs/point_mixture.md)，结果单独保存。

## 处理自己的截图

### 1. 确定格点和文字行

把输入图和有权使用的字体放在本机。字号单位为像素。下例假设白底黑字，按区域平均值打码。

```bash
mosaiclab prepare private/input.png --font private/font.ttf --size 32 --mode mean --out runs/first
mosaiclab view runs/first/editor.html
```

在图片上拖动，一行画一个框，边界尽量贴近文字，避开气泡边框和涂抹外缘。检查字数、背景和文字颜色的绿色通道值。可先按框宽估算，再修改。混排时可输入 `中中0a` 这样的字宽示例。点「复制 JSON」替换并保存 `runs/first/job.json`，远程环境中下载文件也要放回同一目录。

- 已知行框可重复传入 `--line 左 上 右 下 字数`，右、下边界不含。相对路径以 job.json 所在目录为基准。
- 默认遍历 GB 2312 的 6,763 个汉字。包含英文、数字或标点时请加 `--charset-file private/chars.txt`，使用 UTF-8 文本，每个非空白字符单独入表。字宽示例不会自动扩充字表。
- 整图估计会受界面干扰。保存行框后可以再运行下列命令检查周期和偏移。网格原点使用整张图的坐标。原图若被缩放，先看 warnings 和 fractional_alternative。

```bash
mosaiclab grid runs/first/job.json
```

### 2. 逐字枚举，再搜整句

```bash
mosaiclab run runs/first/job.json --auto-grid --limit 40 --out runs/initial
mosaiclab view runs/initial/report.html
```

`--auto-grid` 会用标出的多行联合估计网格。已经在编辑器确认了格长和起点时，去掉这个选项即可使用手动值。遇到不可靠的整数估计，查看 [格点说明](docs/grid.md)。手机截图有已校准的原始取样点时可选 [显式取样模式](docs/points.md)，它需要安装 `python -m pip install -e '.[points]'`。

程序逐字遍历字表，保留误差不高于门槛的所有候选。一个字位为空时，整句结果也留空。默认按像素误差搜索。如有独立语料，可每行一句写入文本文件，用二元语言模型重排。

```bash
mosaiclab rank runs/initial --corpus private/corpus.txt --limit 60 --scale 20 --k 5 --out runs/alternate
```

重排复用完整误差矩阵，不需要重绘字形。门槛只对当前假设有意义。改字体、字数、格点或取样方式时重新执行 run。

| 文件 | 用途 |
|---|---|
| editor.html、grid.json、job.json | 检查框选、格点候选与实际任务配置 |
| slots/、slots.csv | 查看字位裁片、边界、入围数和字表 |
| evidence.json、errors.npz | 保存配置摘要、哈希、渲染版本和筛选前的完整误差 |
| report.html、results.json | 查看每行的字位、误差、组合数和整句排名 |
| prompt.md、model.jsonl | 交给模型的规则和逐行候选，不含原图与答案字段 |
| comparison.html、metrics.json | 揭晓真值后检查每行丢字位置和排名 |

### 3. 让模型参与

可将上步的 prompt.md 与 model.jsonl 一起交给本地模型，让它结合相邻消息提出多组整句。没有模型也能独立运行前两步。下面是两行模型回复的格式示例。

```json
{"id":"1","candidates":["下周出发","明天出发"]}
{"id":"2","candidates":[]}
```

```bash
mosaiclab check runs/initial private/reply.jsonl
```

check 逐字核对，列出超限字的实际误差，不会自动放宽门槛。模型也可以参与排版判断，见 [协作流程和文件约定](docs/workflow.md)。

### 4. 揭晓答案与回测

把每一行准确抄成以 id 为键的 JSON 对象，例如 `{"1":"明天出发","2":"下雨改期"}`。只在冻结候选之后使用这份文件。

```bash
mosaiclab evaluate runs/initial private/truth.json --proposals private/reply.jsonl --out runs/checked
mosaiclab sweep runs/initial private/truth.json --limits 20 30 40 60 80
```

没有模型回复时去掉 `--proposals private/reply.jsonl`。先看真字入围数、空位数、能拼出原句的行数，再看首选和前 K 名命中。扫门槛用来做诊断，最终结果应以没见过的新截图为准。

## 项目状态

- [样本回测与已知局限](docs/experiments.md) 汇总本地实测。粗格下整句命中率仍很低。手绘遮挡、JPEG 缩放和字体差异都可能破坏假设。
- [开发与发布检查](docs/development.md) 说明测试、打包和隔离私有数据的方法。
- 默认不调用外部模型或上传文件。候选、裁片和预览都可能泄露原文。使用 private/ 存放本地材料，使用 runs/ 存放输出。请勿将这些目录或带答案的 HTML 对外发布。
- 当前为本地开发版。公开发布前需由项目所有者选定许可证并复核资源授权。
