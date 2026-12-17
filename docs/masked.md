# 本地掩码模型校对

该可选脚本对 `mosaiclab substitute` 生成的视觉候选使用本地 BERT 掩码语言模型打分。准备 Google `bert-base-chinese` 的本地模型目录，包含 `config.json`、`vocab.txt` 和 `model.safetensors`。在有 PyTorch、Transformers、safetensors 和项目现有 NumPy 依赖的 Python 环境运行。模型加载设置为仅本地文件，脚本不会上传数据。

```bash
python scripts/masked_local.py runs/substitute --model private/bert --prediction runs/initial/prediction.json --out runs/masked
```

`--prediction` 是行号到整句文本的 UTF-8 JSON 对象。必须与 `substitutions.json` 的行号一一对应，预测每行的字符数必须与生成候选时的冻结文本一致。输出目录必须是新目录。按需求设置 `--threads 6`、`--batch-size 16`、`--scale 2.5`、`--margin 2.0`、`--visual-limit 16.0`。输出为 `prediction.json` 和 `audit.json`，后者记录替换位置、两个视觉代价、语言增益及合并增益。

默认每个字符单独掩码，输入上下文均为原始预测句。只修改字表和模型词表中都存在的基本汉字。当前字的视觉代价必须有限，候选字的视觉代价不得超过门槛。语言增益与合并增益均至少达到 margin 才替换，合并分数是语言对数概率减去视觉代价除以 scale。多个合格候选取合并增益最高者，同一行各处同时替换。

视觉代价是针对生成 substitute 时的冻结句计算的。如果预测句已经改动过其他位置，该代价不能准确反映新上下文中的字形贡献。审计文件的 `frozen_text_matches` 标示每行是否一致。需要更严谨的视觉约束时，应基于当前整句重新计算替换代价。结果只是模型建议，仍需回测，不能把流畅的文字当作原文。

## 通知类单点图

手动运行可附加 `--notices --scale 1 --margin 1.5 --visual-limit 14`。从 [pipeline](pipeline.md) 启用 schedule 搭配 BERT 时会自动设置这些参数。输入行按替换表顺序排列，建议每个任务使用同一组相关通知。

每轮对所有行使用上一轮的结果，同时更新各处。每行前后各取最多 20 个字符作上下文，较短的行按独立句子处理。连续数字后的年月日、星期和编号等结构会保持不变。其余位置同时考虑汉字与常用中文标点。标点换成汉字额外加 0.5 分，反向减 0.5 分。语言增益至少为 1，合并增益至少达到 margin。结果不变时提前停止，最多运行三轮。audit.json 记录每次修改的轮次。

日期和其他文字的视觉代价始终来自同一份冻结矩阵。若几行来自不同话题，旁边的文字也可能误导模型。

## 粗格均值图的额外复核

在完整流程里，同一张图片的几行消息来自同一话题时，给 mean 联合排版任务同时传入 `--bert` 与 `--context-check`。这会在 masked/ 的常规逐行校字之后，额外写入 context/。也可以单独从已有校字结果重放这一步。

```bash
python scripts/masked_local.py runs/reading/substitute --model private/bert \
  --prediction runs/reading/masked/prediction.json --context-check --out runs/context
```

复核阶段取前后各最多 20 个字符作上下文。先在字表与模型词表共有的汉字中，按语言分数减去视觉代价除以 scale 选出第一名。只有该字的语言分数更高，视觉代价更低且小于 0.5，合并分数至少提高 0.5，才整位替换。首选不合格时保留原字。复核门槛固定，普通校字的 margin 与 visual-limit 不参与这一步。默认 scale 为 2.5。

该选项不会改动英文字母或数字。邻行可能与正文无关，复核也可能强化错误。按行查阅 audit.json 中的图像和语言增益，再决定是否使用复核结果。
