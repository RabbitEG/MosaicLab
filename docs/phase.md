# 显式取样的亚像素复核

用于同一张图中已对齐、黑字白底的短消息。先按[显式取样](points.md)标注每行的起笔位置、基线、字距、字数和采样点。需要 Python 3.11 以上、项目源码和 `points` 依赖。脚本不读取参考答案或话题信息。

## 1. 计算逐位全字表

在仓库根目录执行。已有 [single_image](single_image.md) 的 `samples` 输出时直接从第二条开始。

```bash
python scripts/single_image.py runs/first/job.json --out runs/single --corpus private/corpus.txt
python scripts/point_phase.py runs/single --out runs/phase
python -m mosaiclab.phase_map runs/phase --out runs/sheet --corpus private/corpus.txt
```

没有通用语料时，两处 `--corpus` 都可省略。这样用均匀字频，摘要中不列双字搭配。已有兼容的二元计数文件时，两处都可改用 `--legacy-lm`。生成搭配时会复核源文件哈希。不要将参考原文作为语料。

- `runs/phase/scores.npz` 保存每行全部字符的相对代价、字表、行 ID 和通用对数字频。代价越小，字形越符合点的观测。允许直接检查任一候选，包括未进短表的字。
- `runs/phase/clues.json` 按相对代价减去 0.65 倍对数字频从小到大排列。默认每位取前 600，可用 `--top` 修改。列出的 errors 是相对图像代价。候选数量只是查看预算，排到最后的字也未必有足够证据。
- `runs/sheet/map.txt` 首先逐行列出每个字位的前两名。斜线后是相邻位置上分数最好的搭配。详细区每行依次给出位置、前五个候选及相对综合代价、第 6 至 10、第 11 至 25、第 26 至 50 名，以及最多三组双字搭配。双字分取两个图像代价之和，减去 0.75 倍对数转移分和 0.55 倍前字对数字频，加上 0.15 倍后字对数字频。每位最多用前 600 个候选配对，不跨行。搭配只供阅读者参考，自动复核不使用该表。

## 2. 让本地模型做第二轮复核

在装有本项目、PyTorch、Transformers 和 safetensors 的环境中运行。需要已下载的中文 BERT 掩码模型。

```bash
python scripts/context_local.py runs/single --model private/bert-base-chinese \
  --phase runs/phase --phase-weight 0.75 --out runs/rechecked
```

第一轮仍用原图的候选表，第二轮用第一轮冻结的预测作上下文。新字仍须通过原表的视觉门槛。两轮都保护同图中重复的片段。第二轮使用全字表的代价矩阵，调整展示数量 `--top` 不影响自动结果。程序会核对输入文件和矩阵的哈希、行序、字数与字表。

`--phase-weight` 为新代价的比重，取值 0 至 1。指定 `--phase` 时默认 1，取 0 可对照重复运行旧方法的效果。示例的 0.75 是在已知样本上挑选的实验值。省略两个选项即可复现旧版单轮复核。检查 `prediction.json` 和 `audit.json`，后者记录第一轮预测、两轮编辑和参数。

可接着运行[连续片段复核](spans.md)，它只允许从相位短表中选字。若采用新预测，导出卡片时将 `runs/rechecked/prediction.json` 换成 `runs/spans/prediction.json`。

## 3. 可选的独立读表

```bash
python -m mosaiclab.cards runs/phase runs/rechecked/prediction.json --hide-text --out runs/blind
python -m mosaiclab.cards runs/phase runs/rechecked/prediction.json --out runs/cards
```

可以将 `map.txt`、`runs/blind/cards.json` 和 `runs/blind/check.py` 交给三个相互隔离的阅读者。隐藏机器首选后仍可能泄露原文信息，请按处理原图的权限保管这些文件。阅读者只看同一张图的候选。推荐要求每行给一条符合长度和候选的推测，各自用行 ID 到字符串的 JSON 对象保存。可先用 `python runs/blind/check.py 1 --top 30` 查看行 1，再用 `python runs/blind/check.py 1 "候选句"` 检查。行号以实际 ID 为准。

收齐三份回复后，用保留首选的卡片重排。模型使用本地因果语言模型。详见[多排版与复核](layouts.md)。

```bash
python scripts/card_rerank.py runs/cards runs/a.json runs/b.json runs/c.json \
  --guard-edits --model private/causal-model --out runs/reviewed
```

如果原预测某字排在短表以外，无法在同一张表内比较整句。程序会发出警告，保留该行并在 `review.json` 中标为 `baseline_outside_paths`。可用更大的 `--top` 重新导出并检查。请单独统计自动预测和使用额外回复的结果。阅读者可能一致地填入同一个常用搭配。只有在预测冻结后，才用 `python -m mosaiclab.coverage` 检查参考文字的实际覆盖。

## 计算方式和适用范围

- 输入需有相同的字号、左边界和字距，基线和画布采样坐标取整数。每格 1 至 64 个点，整图最多 64 行、256 个字位。单个字号的缓存限 256 MiB。字体需要覆盖整个字表。沿用[逐点混合模型](point_mixture.md)的绿色通道中位数和标称字框归属。不要把气泡框、图标或相邻字的点算进当前字。
- 在 4 倍尺寸关闭字体提示进行栅格化，对每个 4×4 窗口取平均。水平方向共 11 档，垂直方向 7 档，间隔 1/4 像素。同一组候选起笔偏移、字距偏移和取整规则共同决定一行内每个字的横向偏移。另测 7 档字号和 3 条灰度曲线。每点用带离群下限的连续灰度损失，跨点相乘。
- 给一行评分时，依据其他行对各组配置的支持度分配权重，排除当前行。各字按通用字频加权求和，行内取对数后相加，再将其他行的合计减半并加上配置先验。单行任务只有配置先验。第二次栅格化按这些权重合并每字的匹配分，取负对数后减去本字位的最小值。通过两次计算避免常驻所有字号的缓存。
- 仅适用于已知取样几何的 `samples` 模式。未知字体、混合字宽、跨字覆盖、不同底色、自动找格偏差都可能让排名失真。分数未经概率校准。详见[实测与失败对照](experiments.md)。
