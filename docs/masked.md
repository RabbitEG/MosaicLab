# 本地掩码模型校对

该可选脚本对 `mosaiclab substitute` 生成的视觉候选使用本地 BERT 掩码语言模型打分。准备 Google `bert-base-chinese` 的本地模型目录，包含 `config.json`、`vocab.txt` 和 `model.safetensors`。在有 PyTorch、Transformers、safetensors 和项目现有 NumPy 依赖的 Python 环境运行。模型加载设置为仅本地文件，脚本不会上传数据。

```bash
python scripts/masked_local.py runs/substitute --model private/bert --prediction runs/initial/prediction.json --out runs/masked
```

`--prediction` 是行号到整句文本的 UTF-8 JSON 对象。必须与 `substitutions.json` 的行号一一对应，预测每行的字符数必须与生成候选时的冻结文本一致。输出目录必须是新目录。按需求设置 `--threads 6`、`--batch-size 16`、`--scale 2.5`、`--margin 2.0`、`--visual-limit 16.0`。输出为 `prediction.json` 和 `audit.json`，后者记录替换位置、两个视觉代价、语言增益及合并增益。

每个字符单独掩码，输入上下文均为原始预测句。只修改字表和模型词表中都存在的基本汉字。当前字的视觉代价必须有限，候选字的视觉代价不得超过门槛。语言增益与合并增益均至少达到 margin 才替换，合并分数是语言对数概率减去视觉代价除以 scale。多个合格候选取合并增益最高者，同一行各处同时替换。

视觉代价是针对生成 substitute 时的冻结句计算的。如果预测句已经改动过其他位置，该代价不能准确反映新上下文中的字形贡献。审计文件的 `frozen_text_matches` 标示每行是否一致。需要更严谨的视觉约束时，应基于当前整句重新计算替换代价。结果只是模型建议，仍需回测，不能把流畅的文字当作原文。
