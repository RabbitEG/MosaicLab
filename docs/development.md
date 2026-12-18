# 开发和发布检查

使用 Python 3.11 及以上版本。代码只依赖 NumPy 和 Pillow，指定取样点模块额外依赖 freetype-py。可在隔离环境运行以下检查。

```bash
python -m pip install -e '.[points]' build ruff
python -m unittest discover -s tests -v
ruff check src tests scripts
python -m build
python scripts/check_dist.py dist/*
```

单元测试覆盖网格估计、取样、字体缺字、动态规划与穷举对比、HTML 转义、命令行全流程、模型弃答及单页预览。某些测试需要系统字体或 Chromium，缺失时会跳过。合成样本由 demo 动态生成。CI 配置在 .github/workflows/test.yml。

| 入口 | 职责 |
|---|---|
| cli.py、workflow.py | 读任务、校验、计算证据、生成候选、导出 |
| editor.py、grid.py | 行框编辑、整数网格和小数周期建议 |
| match.py、points.py | 两套字形测量后端 |
| search.py | 无语料的像素排序、本地二元语言模型和旧计数适配 |
| report.py、view.py | 独立 HTML 和单文件回环预览 |
| renderer.py、joint.py | 小数字形、变宽排版和共享格子搜索 |
| width_first.py | 单点图先估宽度，按排版解码 |
| scripts/context_local.py | 稀疏采样的同图上下文复核和重复短语保护 |
| scripts/pipeline.py、scripts/single_image.py、scripts/masked_local.py | 组合运行、单图路由与逐字校对 |
| emoji.py、substitute.py、terms.py | 彩色字符、单字替换和专名检索 |
| scripts/regression.py、scripts/rerank_local.py | 分组回测与可选的离线语言模型重排 |
| links.py、initials.py、reflow.py、sentence.py | 词组补全、拼音首字母、重算字宽和整行复核 |
| scripts/margin_review.py | 用本机两个语言模型单列超限投票实验 |
| scripts/word_review.py | 对照整词提案和掩码模型查错 |
| clues.py、ballot.py、consensus.py | 完整候选与词组、固定字位整句核对和混排投票 |
| scripts/point_mixture.py、scripts/point_edges.py | 单点多配置与笔画边缘排序 |
| constrained.py、scripts/constrained_local.py | 候选约束的本地模型解码与审计 |
| coverage.py | 推理后检查候选覆盖与并列排名 |
| evaluate.py | 模型输出校验、原文回测、门槛扫描 |

新增后端时，保留按位置和字符索引的二维误差矩阵。有限误差越小越匹配，缺字或无观测返回正无穷。不读答案。入围门槛和排序权重分开记录。为新实验标明对照条件、样本出处、字体和渲染版本。

## 公开前

1. 检查 git status 和 git ls-files，确认没有样本、回包、答案、个性化路径、凭证或字体。有需要时采用全新的公开仓库和专用 Git 身份。
2. 检查源码包和 wheel。check_dist.py 辅助发现已知的私有目录、非预期文件、内嵌长图和当前机器路径，不能代替人工审查。不要直接压缩整个工作目录。
3. 由项目所有者确定代码许可证，确认依赖与参考材料的再分发范围。实验库的通用代码不随附旧项目代码、第三方语料和字体。上游中文工具的历史对照见 [cn-pixel-recovery](https://github.com/byydzh/cn-pixel-recovery)。
