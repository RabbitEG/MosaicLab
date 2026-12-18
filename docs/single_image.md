# 单张截图流程

从源码根目录运行。先按 [README](../README.md#处理自己的截图) 准备图片、字体和包含行框、字数与采样信息的 job.json。自动网格仍需检查，字体、字号、打码方式和字数有误会影响结果。安装本项目和 FreeType 支持后，使用新的空目录。

```bash
python -m pip install -e '.[points]'
python scripts/single_image.py runs/first/job.json --out runs/single
```

入口不读取答案、主题或外部提案。它保留图像标定和行信息，重新设置标准字表，原 job 中自定义字表不会沿用。samples 使用 GB 2312 汉字，mean 和 point 还加入 ASCII 字母、数字和常见标点。字符替换只能在字表内进行，表情另走彩色字形匹配。检查 `runs/single/job.json` 确认实际配置。

mean 按字距和网格大小选择粗格或细格流程。point 使用先估字宽并自动探测日程字段的流程。samples 使用固定字位，再运行[自适应逐点混合排序](point_mixture.md)。自动网格置信度不足时会报错，需要先检查并指定网格。结果依赖采样与渲染假设，不保证原字在候选中。

point 首轮按字宽分组，默认只搜索汉字、常用中文标点、英文字母、数字和部分数字分隔符。即使字表包含某个符号，首轮也可能没有对应的排版。需要 ASCII 标点、中文引号等额外符号时，可在原始 job 的 `width_first` 中设置 `"symbols": true`。它会增加排版分支，稀疏观测下可能把英文字母误判成标点。自动探测到日期后，无日程或列表结构的行仍可搜索英文字母。日程行本身不支持任意英文混排。

`reading/prediction.json` 是流程预测，`clues/summary.txt` 和 `clues/clues.json` 用于检查逐位候选，`recipe.json` 记录路由、参数和输入哈希。samples 另有 `mixture/`。每次使用新输出目录，输出可能包含敏感文字和图片信息。

可选语料和模型均须事先在本机准备。`--corpus` 与 `--legacy-lm` 二选一。掩码模型用 `--bert`，因果模型用 `--causal`，可用 `--model-python` 指向安装了 NumPy、PyTorch、Transformers 和 safetensors 的本地环境。模型加载不联网。

```bash
python scripts/single_image.py runs/first/job.json --out runs/single-model \
  --corpus private/corpus.txt --bert private/bert-base-chinese \
  --causal private/causal-model --model-python /path/to/python
```

模型按路由启用。samples 不使用 BERT 或因果模型，point 使用 BERT 复核，粗格 mean 可以同时使用两者，细格 mean 只使用 BERT。point 有语料或旧统计模型时启用字频代价。不要使用回测答案作为语料。

## 用同图上下文复核稀疏采样

在装有本项目、PyTorch、Transformers 和 safetensors 的环境中运行。该步骤适用于 point 和 samples。需要本地中文 BERT 掩码模型，目录应包含模型配置、safetensors 权重和 vocab.txt。

```bash
python scripts/context_local.py runs/single --model private/bert-base-chinese \
  --out runs/rechecked
```

输入来自上一步的同一个输出目录。程序核对任务、首选、候选表与测量文件的哈希。每轮把待复核位置分成至多 7 组，依次遮住每组位置，用同图其他字符预测。下一轮使用候选分布与掩码向量的混合，减少过早定字的影响。共计算 6 轮，每轮比较 3 种图像权重。仅当一个替换得到至少 12 次支持、支持它的分数增益中位数至少 2 时才采纳。如果改动会破坏另一行也保留的连续三个汉字，则跳过该改动。各轮共享模型和图像，这个票数不能解释为概率。

普通聊天只复核汉字。日程模式也允许一部分中文标点参与，保留标题括号和已识别的日期字段。整张图加分隔符须在模型上下文长度内，缺失整行预测或行长不符时会报错。默认使用 CPU 和 float32，可在支持的设备上试 `--bf16`，输出可能有差异。

- 查看新目录中的 `prediction.json` 和 `audit.json`。后者列出支持次数、分数增益、图像代价、是否在原表内和受保护的改动。原目录保持不变。
- 默认新字必须在原字位的过线表里。point 可额外指定 `--review-limit 21` 做更宽松的对照。该数值直接替换原视觉代价上限。检查 `in_table` 为 false 的改动，单独报告这次结果。samples 保留原表的入围门槛。已对齐的黑字白底短句可再用[亚像素复核](phase.md)重算图像代价。
- 该步骤沿用已有字数和排版。选错了数字或英文字母的位置，换字可能无法修复。模型可能把少见专名改成常用词。

要比较多种字宽假设，继续用[多套排版和逐字复核](layouts.md)。可以用本地模型选择整行排版，也可以导出不带首选文字的候选表。

## 受候选约束的模型提案

准备本地因果模型及其 tokenizer，在装有 PyTorch、Transformers 和 safetensors 的环境运行。此步骤可选，不需要上一步启用模型。

```bash
python scripts/constrained_local.py runs/single/clues --model private/causal-model \
  --out runs/constrained
```

解码只允许逐位候选中的字符，结合图像代价与模型分数搜索。`--beam`、`--weight` 调节搜索宽度和图像代价权重，`--chat` 使用通用中文聊天前缀。仅使用能独立解码为完整字符的词元。不支持由多个碎片词元拼出一个汉字。模型词元、候选字表或搜索宽度可能使完整路径不存在，空结果不表示文字不存在。`proposals.json` 是各行提案，`audit.json` 记录路径与代价，不会修改原预测。模型在 CPU 本地加载，长行可能耗时，`--max-length` 可跳过过长的行。

## 冻结结果后检查覆盖率

另行准备以行 ID 为键、原文为值的 JSON 文件。确认预测和候选已经冻结后再运行。

```bash
python -m mosaiclab.coverage runs/single/clues private/truth.json \
  --prediction runs/single/reading/prediction.json --out runs/coverage
```

`coverage.json` 统计真字是否在候选中、整行是否可由候选拼出，以及按显示顺序和图像分数并列区间计算的前 K 覆盖。可用 `--at 1 10 30` 指定 K。给出预测后还区分字表缺字、候选排除和排序错误。该工具在推理后单独运行，答案不会反馈给识别流程。
