# 从多套排版到逐字复核

一行里有半角数字或英文字母时，排错一个字宽会让后面一串字的取样点一起偏移。可以保留几种完整排版，分别列出每个位置的候选。先看下表这个简化例子。

| 排版 | 第一个位置可选 | 第二个位置可选 |
|---|---|---|
| 1 | 甲、乙 | A |
| 2 | B | 丙、丁 |

「甲丙」的两个字各自都入过围，却没有一套排版能同时容纳它们。检查整句话时要保留排版编号。即使共用一套排版，相邻字符也可能影响同一个色块，逐字过线仍不能证明原文。

## 1. 计算各排版的完整替换表

从源码根目录运行。下面假定已经按[单图流程](single_image.md)生成了 `runs/single`，安装了 `.[points]`，并且输入是粗格单点的 `point` 任务。每一步用新的输出目录。

```bash
python -m mosaiclab.layouts runs/single/job.json runs/single/reading/joint/joint.json \
  --k 4 --out runs/layouts
```

- 取联合搜索已经给出的前 4 条路径。如果搜索只返回 2 条，就只测量 2 条。不会重新搜索，也不会保证 4 条路径各有不同的横坐标。
- 每条路径都固定其他字形，逐位替换所有满足宽度容差的字。默认容差为 0.5 像素。每位减去这个位置的最小代价，不符合字宽或字体要求的字记为正无穷。不同路径上的零分不能直接比较。
- `layouts.json` 保留字符顺序、原始候选文字、横坐标、间距和路径代价。`scores.npz` 用从 0 开始的行序号做键，三维数组依次为路径、字位、字符。没找到路径时第一维为 0。读取时核对原图、字体、任务、联合搜索文件和分数存档，原文件要留在原路径。目录含本地绝对路径。
- 这一步也支持 `mean` 联合搜索。手机 `samples` 已固定每个字的采样点，可以直接跳到第 3 步。

## 2. 可选的本地自动复核

适用于先估字宽的 `point` 任务。先取得基于第一条路径的预测。可以直接使用 `runs/single/reading/prediction.json`，也可以使用同图上下文复核的结果。回测用了后者，运行方式如下。

```bash
python scripts/context_local.py runs/single --model private/bert-base-chinese \
  --review-limit 21 --out runs/rechecked
python scripts/layout_review.py runs/layouts runs/rechecked/prediction.json \
  --model private/causal-model --out runs/switched
```

第一条命令需要在装有项目和掩码模型依赖的环境中执行。第二条命令需要 FreeType，可用 `--model-python /path/to/python` 单独指定装有 PyTorch 和 Transformers 的环境。模型从本地目录加载。候选文本经子进程的标准输入传递。两条命令都不需要话题词表。

程序保留第一套排版已经校对过的文字，在其他路径上替换不再过线的位置。它也尝试一并替换横坐标变动超过半个像素的字和 ASCII 字段。跳过无法渲染的基线、含字表外符号的行以及会改动已识别日期或列表编号的方案。默认只考虑原搜索代价比第一条高出不超过 5 的路径，整条新句必须在该路径上逐位通过 21 的门槛。

程序再按各字真实字宽从行首重绘，检查积累的横坐标偏移是否超过容差。它用同图之前最多 90 个字符作上下文，比较完整行和行尾换行的语言模型分数。从语言分增益中扣掉原搜索代价、整行像素误差、行宽误差各自增加的部分。净增益达到 4 才允许切换。以上参数是开发样本上的经验选择。可用 `--limit`、`--max-cost`、`--context-chars` 和 `--margin` 调整。

`prediction.json` 给出新预测，`review.json` 记录原句、待评分的方案、排版号、得分、上下文和输入哈希。可以在这里结束，也可以接着运行[连续片段复核](spans.md)。如果采用新预测，下一步导出卡片时将 `runs/switched/prediction.json` 换成 `runs/spans/prediction.json`。

## 3. 可选的独立模型复核

将单张截图对应的候选表导出到专用目录。这里的输入预测可替换为第一套排版的预测。导出器检查同图、同行、同字表及第一条路径的逐位矩阵，拒绝带词典或话题统计的候选表。传入的预测仍需自行确认来源。

```bash
python -m mosaiclab.cards runs/single/clues runs/switched/prediction.json \
  --layouts runs/layouts --limit 21 --max-cost 6 --out runs/cards
python -m mosaiclab.cards runs/single/clues runs/switched/prediction.json \
  --layouts runs/layouts --limit 21 --max-cost 6 --hide-text --out runs/hidden
```

手机 `samples` 省略 `--layouts`，直接使用该图的原候选表。下面的 `runs/mobile` 和 `runs/mobile-review` 分别是手机单图输出和默认门槛的同图复核输出。此时忽略布局筛选参数，候选按原表保留，显示代价可包含混合排序分。

```bash
python -m mosaiclab.cards runs/mobile/clues runs/mobile-review/prediction.json \
  --out runs/mobile-cards
```

通常只需查看 `short.txt`。它列出第一条路径每位最多 70 个候选，以空格分为前 10、接下来 25 和最后 35 个。完整过线表在 `cards.json`，按排版分别列出。多排版模式先按门槛和路径代价筛选，再用图像分和通用字频排序。显示的图像分保留三位小数。先筛选再舍入。

进入相应目录后可以只用 Python 标准库查询。用自己的行号和候选替换示例。最后一条输出每条路径的编号、没过线的位置和逐位代价。空的未过线列表表示这条路径能容纳所有字。排版编号和字位均从 1 开始。

```bash
cd runs/cards
python check.py
python check.py 1 --top 30
python check.py 1 '候选甲' '候选乙'
cd ../..
```

给复核者的材料可以只含 `short.txt`、`cards.json`、`check.py`。使用隐藏版会把机器首选与各排版的原始文字换成占位符，不导出预测文件。候选本身仍可能透露原话。可在本机隔离目录里使用以下提示。

> 请只依据当前目录的一张图推断文字。先看 short.txt，空方框表示需要填写的字。用 check.py 查询整句能否在同一条路径上过线，可查 cards.json 的其他候选。上下行可能相连。逐行保持字数，保留标点与大小写，不查其他文件或外部资料。将每个行号字符串映射到唯一一条候选字符串，保存为 UTF-8 JSON 对象，不加解释。

用保留机器首选的原目录核对一份或多份回包。每份回包必须完整，不要重复传入同一份回复，也不要让复核者看到别人的答案。

```bash
python -m mosaiclab.card_vote runs/cards runs/a.json runs/b.json runs/c.json \
  --out runs/voted
```

每位需要超过半数的支持才能提出改动。程序在每条路径上保留该路径能容纳的多数改动，其余位置沿用原字。整句仍需在这条路径上全部过线。按保留下来的改动的总票数选择，最高票出现不同句子时保留原句。仅提供一份回包时也会检查每个改动。默认不会把表外的改动写入结果。基线原本就含表外字符且没有过线新句时，仍会保留基线。

`votes.json` 给出每份原始回包能完整通过的路径、每位的多数提议和拼合方案。`prediction.json` 存结果。拼合可能得到所有复核者都没写过的新句。该步只检查同一路径的逐位候选，不重新渲染。来自同类模型的多份回复可能共享偏差，票数不能当成正确率。

## 4. 可选的三份回包重排

单纯投票容易漏掉只有一份回复提出的好片段。使用同一批回包和同一份原始候选表，可以让本地因果模型再比较一次。此步骤与上面的投票命令并列，直接读取原始卡片目录。需要恰好三份回复，流程不会自动生成这些回复。

```bash
python scripts/card_rerank.py runs/cards runs/a.json runs/b.json runs/c.json \
  --model private/causal-model --out runs/compared
```

它会比较原句、每份回包中过线的改动和多数票结果。相隔至多一个未变字符的修改先连成一段，分别比较局部修改及一份回复中的整组修改。识别出的日期、星期和编号受保护。只在能完整容纳原句的第一条路径上重排。如果原句含表外字符，该行保留原样。不同路径的逐位代价各自扣除了对应的最小值，不能直接相减。要切换排版，请用第 2 步重绘整行。

每个方案都带换行计算同图语言分。每个位置与一份回复相同就计 1 票。逐位视觉代价 `v` 按 `3 × ln(1 + v/3)` 压缩后相加。当语言分增量加上两倍的票数增量，再扣掉视觉代价的增量，最高净增益达到 `--margin` 的默认值 4 时选新句，否则保留原句。多数票只是输入之一。这个经验分数没有概率含义。

可选加 `--guard-edits`。只有最高分方案相对原句的平均每个改动字的净增益达到 `--margin`，并且领先次选至少相同分数时，才接受改写。最高分并列时保留原句。被拒的首选不会由次选替代。检查 `review.json` 中的 `changes` 和 `runner_gap` 可核对改字数与分差。此选项在短句上可能减少误改，也可能漏掉有价值的修正。

查看 `review.json` 可核对候选、票数、分数增量、模型文件哈希和改动。模型与第 2 步可以使用同一个本地目录，支持 `--model-python`。模型目录只记录顶层常用权重、配置和分词文件的哈希，不包括完整的运行环境。

## 5. 冻结预测后再算覆盖

准备独立的原文 JSON，行号和长度须与任务相符。目标文件必须不存在。

```bash
python -m mosaiclab.layout_coverage runs/layouts private/truth.json \
  --limit 21 --out runs/layout-coverage.json
```

`first` 只看第一条排版，`union` 按字位取所有已测路径的并集，`common_path` 要求同一条排版能同时容纳整行真字。这个统计包括全部已测路径，模型复核时还会剔除部分高代价路径。覆盖率只说明有多少字或行有机会被选中。最终预测用[回归对比](regression.md)单独计分。
