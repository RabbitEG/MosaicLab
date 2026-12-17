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

使用 [本地因果模型](rerank.md) 时加 `--causal`。缩写易断开时可试 `--latin-penalty 2`，需同时指定因果模型。使用 [本地掩码模型](masked.md) 校字时加 `--bert`。两个模型可以单独启用。可用 `--model-python /path/to/python` 指定另一环境的解释器，需包含 NumPy、PyTorch、Transformers 和 safetensors。所有模型均从本机加载。普通单点图校字使用 scale 1、margin 1.8、visual-limit 14，均值图采用校字脚本的默认参数。参数是在现有样本上试出的，换字体或消息类型应当复核。

粗格均值图可在 `--bert` 基础上加 `--context-check`，结合相邻消息再做一次[图像与语言双重检查](masked.md#粗格均值图的额外复核)。两者都支持改动时才换字。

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

英文混排还可设置 `"latin_tail": 3.1`。它只改变连续第三个及以后英文字母的代价，默认 4.1。降低该值可使较长的英文缩写更容易入选。代价过低会把数字或中文错切成英文字母。启用不同的代价还会改变搜索中保留的状态，即使最终只出现短词，候选顺序也可能变化。

### 通知中的日期和时间

当同一张 point 图片含中文通知、日期、钟点或编号列表，可将上例的 `width_first` 换为下面的对象。这个分支默认关闭。英文和中文混排的聊天保留上面的普通搜索。

```json
{"latin": false, "half_end": true, "schedule": true}
```

1. 按年、月、日、星期、时刻、编号等整段尝试。每种字段再按逐字宽度分组，字宽不同的数值不会共用投影位置。年枚举 1990 到 2049，时刻覆盖全天分钟，整刻钟先验较高。这些都是搜索偏好，通用数字仍可能拼出其他结果。若最佳排版没有时间标志或行首编号，该行回退至普通字宽搜索。
2. 用同图重复日期、区间先后顺序与星期关系检查结果。只在原来的数字或星期位置中选择视觉代价符合门槛的替换，不插入或删除字符。假如同图包含互不相关的年份，最好分开运行。无论是否启用 BERT，均输出日期复核记录。
3. 传入 `--bert` 时以日期复核结果为起点，使用[通知校字模式](masked.md)，最多三轮。该设置作用于整张任务，包含没有日期的行。

如果通知中有重复的长短语，另加 `--refine-notices` 可结合逐位候选和同图的重复信息进一步校字。它需要 `--bert` 和 schedule。使用方法与注意事项见[重复短语](notice.md)。

字段投影使用 `field_sigma` 0.095、每点代价上限 `field_cap` 7 和字段先验系数 `field_prior` 1.2。它们属于 width_first 对象，仅影响字段搜索。校验成功仍可能得到错误的日期。应检查原始候选和逐步变化，不能凭一致性确认具体时间。

### 用话题词表找专名

point 模式可在上述命令末尾加 `--wordlist private/words.txt`。模型校字后，程序用原替换矩阵检查所有可编码的多字词和起点。只允许三字及以上的纯汉字词替换等长的汉字片段，每字视觉代价不超过 8，合计得分还需超过所有试探次数的自然对数。每行最多接受一个词。固定字位原有的词表模式仍按其自身误差门槛运行。请只使用预先知道的话题和独立词表。

### 多份独立提案

用 [clues 生成过线字表和词组](clues.md)，保存每位复核者的独立预测，再做图像检查。固定字位运行可重复传入 `--proposal`，每份按行给出有序候选数组。混排可重复传入 `--vote`，至少两份，每份按行给一个字符串。这两个选项互斥，均在原有步骤之后运行。保留原始运行目录时，也可单独执行 ballot 或 consensus。若仍有多个候选，继续[生成短提示、打乱候选复核或重新排版](fill.md)。

### 单独验证模型提议

若另一个模型读了候选表，先让它给出以行号为键、每行一个完整字符串的 JSON 对象。可只交有把握的行。对包含 substitute 目录的运行执行以下命令。

```bash
python -m mosaiclab.review runs/reading private/proposal.json --out runs/assisted --limit 1
```

与自动结果逐行比较。只有长度相同，且每处改动的原字符可评分、新字符视觉代价都在门槛内，才采纳整行。拒绝把问号、方框或星号作为新字符。审核记录在新目录的 audit.json，原预测保留。这里的门槛是替换表中相对该位最小值的代价，不能当作概率。相邻字共享像素，多处替换的整句仍需复查。建议单列模型辅助成绩，并保留模型收到的输入版本。

## 查看结果

| 路径 | 内容 |
|---|---|
| prediction.json | 最后一次选择的行号到文本映射 |
| pipeline.json | 配置哈希、步骤与各步预测哈希 |
| joint/joint.json | 布局与句子候选。可选 causal/ 保留整句重排记录 |
| substitute/substitutions.json | 固定重排后选中的布局，逐字列出门槛内候选。deltas.npz 保留筛选前矩阵 |
| dates/audit.json | 日期分支选定的参考年、支持次数与各位置调整 |
| terms/terms.json | 词表匹配和替换记录 |
| refined/audit.json | 可选通知复核的八轮预测、重复片段和最终替换 |
| context/audit.json | 均值图可选的上下文复核及两项分数变化 |
| masked/audit.json | 掩码模型建议修改的字位、图像与语言分数变化 |
| review.json | 开启 sensitivity 后，视觉首选翻转或有并列第一的字位 |
| ballot/audit.json 或 consensus/audit.json | 独立提案的采纳、拒绝原因和证据哈希 |
| fixed/report.html | 固定字位报告。可选 terms/ 保留词表结果 |

`--sensitivity 0.05` 对整行墨量依次乘 0.95、1、1.05。每个字位在三个条件下纯视觉最优的字分别记在 gain_winners 中。一个字符串中包含多个字表示并列。位置从 1 开始。复核表可能很多，尤其是单点图。未标出的字仍可能错误，彩色符号的字位使用单色占位符评估。输出可能包含私密文本，保存在 runs/ 下。

交给模型时，只提供同一打码版本的候选、行号、字位和必要的已知背景。要求标注表外猜测和无法判断的位置。提交预测后再使用 [独立回测](experiments.md)，按原始截图划分训练与测试。不要把同一句话的另一种打码版本当作独立新样本。
