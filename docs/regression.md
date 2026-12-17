# 回测与基线比较

`scripts/regression.py` 使用 UTF-8 JSON，真值、当前预测与可选基线都按样本名、行号两级映射到文本。允许预测缺失样本或行，计为该行空串。分组可用 `--config` 指定，详见脚本和测试。

```bash
python scripts/regression.py truth.json prediction.json --baseline previous.json --config groups.json --out metrics.json --html report.html
```

常规指标包含逐位正确数、整句命中、按编辑距离计算的字符错误率。提供 `--baseline` 后，终端、JSON 和 HTML 额外给出总体、每组、每个样本的逐位变化，HTML 每行折叠标题也显示变化数。JSON 的 `comparison.lines` 按行记录改变的位置和字符。

逐位变化按真值的字符数及原始下标计算，基线与当前不相等时，原先错误且当前正确计为改对，原先正确且当前错误计为改错，两者均错误计为错换错。空缺的字符视为错误，双边均缺失视为未变化。超过真值长度的尾部分别统计基线和当前字符数，以及尾部不同位置数。逐位变化无需编辑距离对齐，因此与 CER 的变化可以不同。

HTML 和 JSON 可能包含原文与预测内容，按私有实验结果管理。基线差值只描述已标注样本上的结果，不代表未知图的准确率。
