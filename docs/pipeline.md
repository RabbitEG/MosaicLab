# 一份行框配置跑完整个流程

在仓库或解压的源码包根目录执行下列命令。先按 [README](../README.md) 的步骤使用 prepare 框选消息，填写字数和颜色。保留截图原尺寸。保存 job.json 后，请先运行 `mosaiclab grid` 检查观察到的周期与配置是否一致。流程从已配置的行框开始，不能自动确定原始字数、字体、打码算法或缩放比例。流程不接收答案。

## 选择入口

先安装项目和 FreeType 支持。只有启用可选模型时才需要额外推理依赖。命令中的路径都是示例。每次使用新的输出目录。

```bash
python -m pip install -e '.[points]'
python scripts/pipeline.py runs/first/job.json --out runs/reading --sensitivity 0.05
```

- mean 或 point 按照 [联合解码](joint.md) 推定排版，再用 substitute 枚举兼容字宽的替换。默认保留至多 40 个整句候选。字表和渲染假设仍由任务决定。
- samples 自动走固定字位。也可以显式加 `--fixed` 使用已有字宽和切分。已有本地多字词表可加 `--wordlist private/words.txt`，每行一词。固定字位默认取前 3 句。详见 [手机采样](points.md)。
- 可选用 `--corpus private/corpus.txt` 训练本地二元模型，或用 `--legacy-lm` 读取兼容的统计文件。不要把回测原文当作语料。模型和统计文件均需自行准备。
- 每种模式都可用 `--k` 调节解码保留的候选数量。整句重排最多读取前 20 句，增加 k 不保证提高最终命中。

### 可选的模型复核

```bash
python scripts/pipeline.py runs/first/job.json --out runs/reviewed \
  --corpus private/corpus.txt --causal private/causal-model \
  --bert private/bert-base-chinese --sensitivity 0.05
```

使用 [本地因果模型](rerank.md) 时加 `--causal`。缩写易断开时可试 `--latin-penalty 2`，需同时指定因果模型。使用 [本地掩码模型](masked.md) 校字时加 `--bert`。两个模型可以单独启用。可用 `--model-python /path/to/python` 指定另一环境的解释器，需包含 NumPy、PyTorch、Transformers 和 safetensors。所有模型均从本机加载。单点图校字使用 scale 1、margin 1.8、visual-limit 14，均值图采用校字脚本的默认参数。参数是在现有样本上试出的，换字体或消息类型应当复核。

## 单点图先估字宽

如果打码工具在每格复制左上角像素，长句中混杂日期、数字和缩写，可以在 job.json 顶层加入以下配置。完整任务仍要有字体、行框、字表与字数。下例刻意限制为中文和数字。带英文的短消息可把 latin 改为 true。

```json
{
  "mode": "point",
  "width_first": {"latin": false, "half_end": true},
  "joint": {
    "size": 24.8125, "advance": 24.5, "baseline": 21, "offsets": [0.62],
    "gap": 7.25, "punctuation": true, "gamma": 0.445, "sigma": 0.099,
    "beam": 100, "lm_weight": 0.72, "progress": 0.19, "slack": 0.2822,
    "width_sigma": 0.0846
  }
}
```

程序先按字宽、字符类别汇总匹配代价。每个采样点只分给一个字位。路径按下一笔位置及上一字符类别合并，再用二元模型在保留下的排版里搜句。默认最多输出 4 种不同的整句。布局阶段的代价决定整句排序，第二阶段在每种布局内部选字。代价与常规联合搜索不可直接比较。

- 这个分支只用于 point。它支持常用汉字、部分中文标点、ASCII 数字、数字间的冒号和两类连接号，可选 ASCII 字母。未覆盖任意标点、空格及多码点表情。字母切换及数字间隔带有先验。字表里不能缺这些符号。删去 width_first 字段可以切回常规联合搜索。
- half_end 默认 false。启用后只允许部分句末标点采用半角裁边假设。多起点搜索时，其他起点比首个起点额外付出 offset_penalty，默认 1.5。column_cap 默认 13，限制第一轮单列异常点的影响。retain 默认 14，限制第二轮相对于最佳视觉代价的增量。
- 此模式的 progress 是每像素前进奖励，slack 和 width_sigma 的单位为字号倍数。建议将 progress 设为约 0.19 起试。这里使用独立的类别先验，常规联合搜索的 category_weight、run_bonus 和 border 不参与第一遍字宽估计。若从边缘取到了气泡颜色，先重新检查行框。校准错误、极少的取样点和剪枝都可能导致原文丢失。

## 查看结果

| 路径 | 内容 |
|---|---|
| prediction.json | 最后一次选择的行号到文本映射 |
| pipeline.json | 配置哈希、步骤与各步预测哈希 |
| joint/joint.json | 布局与句子候选。可选 causal/ 保留整句重排记录 |
| substitute/substitutions.json | 固定重排后选中的布局，逐字列出门槛内候选。deltas.npz 保留筛选前矩阵 |
| masked/audit.json | 掩码模型建议修改的字位、图像与语言分数变化 |
| review.json | 开启 sensitivity 后，视觉首选翻转或有并列第一的字位 |
| fixed/report.html | 固定字位报告。可选 terms/ 保留词表结果 |

`--sensitivity 0.05` 对整行墨量依次乘 0.95、1、1.05。每个字位在三个条件下纯视觉最优的字分别记在 gain_winners 中。一个字符串中包含多个字表示并列。位置从 1 开始。复核表可能很多，尤其是单点图。未标出的字仍可能错误，彩色符号的字位使用单色占位符评估。输出可能包含私密文本，保存在 runs/ 下。

交给模型时，只提供同一打码版本的候选、行号、字位和必要的已知背景。要求标注表外猜测和无法判断的位置。提交预测后再使用 [独立回测](experiments.md)，按原始截图划分训练与测试。不要把同一句话的另一种打码版本当作独立新样本。
