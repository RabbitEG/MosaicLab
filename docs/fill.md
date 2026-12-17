# 先拼词，再复核整句

适合已经有一轮预测、但部分短句不通顺的情况。准备[逐位字表](clues.md)后，只把短提示和必要的前后文交给复核者。将参考答案、原截图和带评分的回测页面留在评测端。模型可以在本机运行，也可以由人填表。下面的工具都只读本地输入，输出放到新目录。

## 生成短提示

```bash
python -m mosaiclab.links runs/clues --dictionary private/base.dict.yaml \
  --dictionary private/ext.dict.yaml --topic private/article.txt \
  --terms private/terms.txt --style fill --out runs/fill
```

- `--style fill` 每位默认展示前 6 个字。拿三字词两端各前 2 个字组成框架，中间位置遍历全部过线字，每对首尾按词频展示前 12 个补法。另列出前一位前 32 字和后一位前 2 字可组成的双字词。
- `--style connections` 每位默认展示前 30 字，突出候选数不超过 3 的二三字词，另给出常用搭配和三字词补全。原表若只展示了部分词，这里仍只展示其中已保存的部分。
- `--style game` 每位默认展示前 70 字，再列指定术语、话题词和原表词组。适合含专名、技能或其他领域术语的短句。这是默认模式。

词典用 UTF-8，每行第一列是词，末列可给非负整数频次，以制表符分隔。fill 读取有两列及以上的二三字词。可选的 `--topic` 从连续汉字中统计二到四字片段，`--topic-counts` 每行给出词和非负整数频次，用制表符分隔。`--terms` 每行一个 2 到 8 字的汉语术语。这些文件参数均可多次传入。不要把同一条消息的明文用作话题材料。

输出 summary.txt 给复核者阅读，links.json 记录各词位置、话题分数、来源哈希和参数。候选只从原表过线字中选，话题排序同时考虑图像分、频次、长度和指定术语。这个分数无法直接解释成正确概率。需要完整单字候选时仍查 clues.json。新版 clues.json 还记录 scores.npz 的哈希，旧文件仍能使用，但只能核对结构和内容的一致性。

建议让每位提案者单独阅读材料。可按下面的提示进行。

> 根据相邻消息推断问句、回答或感叹，先锁定词组，再填两侧的字。位置从 1 开始，重叠的字只计一次。保留口语、缩写和可能的错别字。按原行号返回 JSON，每行给零到三个字符串组成的数组，最有把握的排第一。没有可靠方案时返回空数组。不要查询参考答案。

## 固定字位的第二轮选择

```bash
python -m mosaiclab.ballot runs/reading/fixed runs/reading/prediction.json \
  private/a.json private/b.json private/c.json --out runs/first
```

默认规则见[整句核对](clues.md)。将 runs/first/review.json 交给另一组复核者。该文件把原预测和逐字过线的提案去重后打乱顺序，不显示来源或排名。原预测作为上下文保留，可能有字未过线。要求每人独立选择一句，返回行号到单个字符串的 JSON 对象。没有合理选项时省略该行。相同的输入始终得到相同的展示顺序。

```bash
python -m mosaiclab.ballot runs/reading/fixed runs/reading/prediction.json \
  private/a.json private/b.json private/c.json \
  --judge private/x.json --judge private/y.json --judge private/z.json \
  --out runs/checked
```

多句过线时，只有曾为某份提案第一名、且获全部复核者严格过半票的完整句子才能替换原预测。弃权计入分母。唯一过线时沿用第一轮规则。所有提案均未过线则保留原预测。至少提供两份复核文件。查看 audit.json 可见原始误差、来源、票数和弃权情况。不同文件也可能来自同一模型，票数不等于独立证据的数量。

## 混排单点图的排版复核

以下两步要求原任务使用 point 和 width_first。保留原图、字体、job.json 和 joint.json。若只是按固定字位打分，跳过本节。

```bash
python -m mosaiclab.reflow private/job.json runs/reading/joint/joint.json \
  runs/reading/prediction.json --rime private/base.dict.yaml \
  --dictionary private/base.dict.yaml --dictionary private/ext.dict.yaml \
  --out runs/reflow

python -m mosaiclab.sentence private/job.json runs/reading/joint/joint.json \
  runs/reading/substitute runs/reflow/prediction.json \
  private/a.json private/b.json private/c.json --out runs/sentence
```

1. reflow 在其他消息里寻找可解释连续英文字母的汉字拼音首字母，长度至少 3 且恰好一处不同。若启用 half_end，末尾括号内有孤立的半角字符时，还尝试用词典补完词语、恢复括号和句末标点。两项分别用带拼音的 Rime 表和词典启用。后面紧接编号条目时推测用分号，否则用句号。该标点有可能猜错。
2. 根据原始起笔位置、字宽和间距重新计算整行格子，计入空白列及末尾宽度偏差。reflow 要求像素代价和总代价各自最多增加 2，且第二名与第一名的总代价差必须大于 1。它使用新的排版假设，结果单列在 audit.json，旧排版下的单字门槛和字表不变。
3. sentence 接收与 ballot 同格式的有序整句提案。各提案先按原始替换矩阵逐字核对。只有唯一过线、至少一次首选且重排后图像代价和总代价都下降才替换。同一文件可含多图行号，额外行号记在审计中。多句竞争时还可把各份首选转换成行号到字符串的映射，按 [consensus](clues.md) 另做逐字复核。逐字合并有时会产生语病，应保留两个版本。

## 单列超限实验

```bash
python scripts/margin_review.py runs/reading/substitute runs/voted/audit.json \
  runs/sentence/prediction.json --model private/bert-base-chinese \
  --causal private/causal --out runs/optional
```

需要[掩码模型](masked.md)和[因果语言模型](rerank.md)的运行环境。输入审计来自 consensus。仅检查多数投票支持、代价高于原上限且不超过其两倍、原位置尚未改变的汉字。对冻结的上下文分别计算掩码模型的本字和附近窗口增益，以及因果语言模型增益。三者均至少为 2 才采用。该结果引入了原字表之外的推断，保留在单独目录，不能混入原门槛的成绩。
