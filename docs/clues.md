# 从逐位字表到整句复核

先按[完整流程](pipeline.md)生成首选。保留原始运行目录。下面的操作只读取本地文件。提案由人或模型另行生成，命令不会向服务发送截图，也不会下载语言模型。

## 1. 生成候选包

任选与输入相符的一条命令。字典和语料均可省略。每次使用空目录。

```bash
# 已知字数和位置，包括 samples 模式
python -m mosaiclab.clues runs/reading/fixed --out runs/clues \
  --dictionary private/words.txt --corpus private/corpus.txt \
  --topic private/topic.txt --prediction runs/reading/prediction.json

# 联合解码后固定所选的混排位置
python -m mosaiclab.clues runs/reading/substitute --out runs/clues \
  --dictionary private/words.txt --prediction runs/reading/prediction.json
```

- 把 summary.txt 交给复核者。它列出每位候选总数和排名靠前的字，以及每个起点和长度能拼出的词。默认显示 90 个字、每组 12 个词，词长 2 到 4。用 `--shortlist`、`--phrases`、`--max-len` 调整。省略 `--prediction` 可让复核者先独立推理，避免受原有首选影响。
- 查完整集合时看 clues.json 的 lines → slots → chars。errors 同序列出每个字的原始代价。shortlist 只是前几名，允许截断并列。spans 包含从 1 开始的位置、长度、词和排序分。找词时遍历完整过线字表，不受短表限制。
- scores.npz 按输入行顺序以 0、1 等字符串作键，存放全字表视觉排序代价，越小越好。另有 charset、line_ids、log_freq。后者是对数权重，加入话题后不保证归一化。只用 `np.load(path, allow_pickle=False)` 读取。原始误差仍在 errors.npz 或 deltas.npz，两个分支的数值不可互比。

### 候选边界

完整集合是给定字表、字体、观测、门槛和当前排版之下，所有有限且不超过原门槛的字。语料和辅助图像分只改变顺序。某位完全没有可用证据时可能得到空表，摘要用 ∅ 表示。混排字符的可替换宽度受所选路径限制，错排版可能把真字排除。相邻位置可能共用同一格，多个单字分别过线也不能证明它们连在一起一定符合原图。

词典支持每行一词的 UTF-8 文本或制表符分隔的词库。首列是词，末列纯数字时作计数。重复词累加，可多次用 `--dictionary`。程序不执行 YAML。回测用过[雾凇拼音的基础与扩展词库](https://github.com/iDvel/rime-ice/tree/main/cn_dicts)，仓库不打包词库。通用语料每行一句。可改用 `--legacy-lm` 读取兼容统计。话题短句可以多次用 `--topic` 加入，避免混入待测消息的原文。若混排任务的字表已经按使用频率排列，可省略语料和话题并用 `--ordered-charset` 估计字频。按编码排序的汉字表不适用。

### 对 samples 加两种视觉排序

```bash
python scripts/point_mixture.py runs/first/job.json runs/reading/fixed runs/mixture
python scripts/point_edges.py runs/first/job.json runs/reading/fixed runs/edges
python -m mosaiclab.clues runs/reading/fixed --out runs/detail \
  --mixture runs/mixture --edges runs/edges --dictionary private/words.txt
```

[混合模型](point_mixture.md)对字号、提示和采样相位变化取平均。边缘模型用模板点上下左右各一个像素估计灰度敏感性，给靠近笔画边缘的点更宽的误差范围。它按固定先验汇总 5 种灰度曲线、3 种噪声尺度和两种字体提示方式，对黑白端点按截断观测处理，留出 2% 异常分量。两个辅助目录都需保留 provenance.json，程序核对证据哈希、字表和行号。

没有辅助模型时，固定字位的排序代价为该位距最小误差的差值除以 scale 后平方再除以 2。启用辅助模型时，原始误差改用尺度 65，截到 6 后乘 0.3。混合和边缘代价分别减去各自的字位最小值，再分别按 1.1 和 0.22 加权。混排直接使用视觉相对代价。字表按频率排序的选项会同时用 0.86 倍视觉代价与按名次估计的字频。这些权重来自已有样本探索，分数没有校准为置信概率。

## 2. 独立生成提案

只提供候选表、行号和真实可见的上下文。保留给模型的输入、提示、输出与版本。同一模型的多次回答可能犯相同的错。用虚构文本演练即可验证格式。

> 按行号和字数推断连续的原话，保留标点、数字和原来的换行。短表没列出的字先查完整字表。无法判断可以略过该行。不要看参考答案或同一原图的其他清晰版本。只输出 JSON。

固定字位可每行给多个句子，按可信程度降序。示例文件内容如下。

```json
{"1": ["明天见", "明早见"], "2": []}
```

混排每位复核者每行只交一个完整字符串，也可略过该行。

```json
{"1": "明天见"}
```

## 3. 把提案送回原图检查

### 固定字位按整句查

```bash
python -m mosaiclab.ballot runs/reading/fixed runs/reading/prediction.json \
  private/one.json private/two.json --out runs/ballot
```

合并去重，同一行只在所有提案中恰好有一句逐字过线、且至少有一份把它排在首位时采纳。缺字、多字、无观测和超限都会记录。没有提案或存在多句过线则保留原首选。唯一性仅针对已提交的句子。候选太少也可能让错误答案胜出。建议同时保留其它合理解释。

### 混排按字位核票

```bash
python -m mosaiclab.consensus runs/reading/substitute runs/reading/prediction.json \
  private/a.json private/b.json private/c.json --out runs/voted
```

同一个字需至少两票，且严格超过全部提案文件数的一半。缺行或字数不同按弃权处理，仍计入分母。仅视觉代价有限且不超过原门槛的多数意见可修改当前字。复核者也可以给多张图合交一份文件，此时各图须使用唯一行号。每份文件至少要命中当前图一行。逐字合并后可能得到没人完整提出过的句子，需检查整句和上下文。

两种命令都保留 prediction.json 和 audit.json，含输入哈希、来源与拒绝理由。也可在 scripts/pipeline.py 最后一步传入多次 `--proposal 文件` 或多次 `--vote 文件`，分别用于固定字位和混排。不要重复提交同一份提案。先冻结预测，再用[回测脚本](regression.md)量化有多少改对、改错和错换错。建议同时报告逐字和整行的成绩。

## 4. 检查逐字投票遗漏的完整词组

混排任务可再用[本地掩码模型](masked.md)核对。运行脚本的环境需要同时能导入本项目和模型依赖。使用 0.6.1 起生成的 clues.json，且生成时提供词典。

```bash
python scripts/word_review.py runs/reading/substitute runs/clues/clues.json \
  runs/voted/prediction.json private/a.json private/b.json private/c.json \
  --model private/bert-base-chinese --out runs/words
```

- 在展示的词里，筛选至少有一位复核者按原位完整提出的词。spans 的 count 统计同一起点、同一长度、给定词典中的全部过线词数，truncated 表示是否只展示部分词。即使 `--phrases 1` 也会正确区分“只展示一个”和“只匹配到一个”。旧表没有总数时需要重新生成。
- 逐位复查原始代价。所有新字符都必须过线。新词视觉代价之和要低于原组合。词长至少为三且该起点与词长恰好只有一个词典匹配时，允许视觉总分略差。唯一性仍受字典覆盖面限制。
- 在相邻行最多各 15 字的上下文内，逐位遮盖，计算替换前后的对数分差。改动位置的分差合计和向左右各扩两字后的窗口分差合计都至少为 2，后者还须大于视觉代价的增加量。不同提议若重叠且选字冲突，两者都放弃。检查沿用同一份冻结首选，保留一次运行的 audit.json 供追溯。
- 多个位置同时变化时，字位共用的马赛克格仍可能使整行评分改变。该步骤适合提出需复核的文本。对高风险用途，不能把结果当作原文证据。

新生成的固定字位和混排测量会把矩阵文件的 SHA-256 写入相应元数据，读取时用于发现误配。没有该字段的旧运行仍可读取。哈希用于核对数据的一致性，无法判断截图来源。

有多句同时过线时，可再做[词组补全、第二轮选择和整行排版检查](fill.md)。
