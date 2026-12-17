# 指定取样点的字形匹配

当马赛克由单点采样产生，且取样点在截图中的位置已经确定，可以调用 `match_points`。字表全部参与比较，输出是字位数乘以字表长度的误差矩阵。单个数值是该字位有效取样点的最大墨量绝对误差，范围 0～255。每个字符相互独立、黑字白底、背景值 255、仅使用绿色通道。墨量为 255 减去像素中位数。

`sampling` 对象的 `points` 数组每项包含四个整数 `[canvas_x, canvas_y, image_x, image_y]`。前两个是原始画布上的取样坐标，后两个是截图上的采样中心。`left` 为首字起始横坐标，`baseline` 为当前行的画布基线纵坐标，`advance` 为字距。各字横坐标为 `int(left + 字位 * advance + 0.5)`。`sample_radius` 指定截图采样半径，中位数区域为 `[x-radius,x+radius) × [y-radius,y+radius)`，默认 5。这里没有计算点位置的步骤。

```python
from PIL import Image
from mosaiclab.points import match_points

errors = match_points(
    Image.open('masked.png'),
    chars='你好世界',
    font='/path/to/font.ttf',
    size=32,
    count=2,
    sampling={
        'left': 30,
        'baseline': 55,
        'advance': 32,
        'sample_radius': 3,
        'points': [[40, 40, 40, 40], [72, 40, 72, 40]],
    },
)
```

字体缺字和没有任何有效采样点的字位对应 `inf`。同一点可能受到多个字位的候选字符影响时，独立逐字打分不成立，函数会抛出错误。这项检查依赖当前字表，未检测字表以外的笔画。截图中某点有墨量却没有任一字表字符能够影响时同样报错，建议检查坐标、字体、字距及背景颜色。连续手涂导致的混合取样或截屏拉伸需要其他模型。

这里使用 freetype-py 绘制字形并禁用 hinting。FreeType 实现版本、字体文件和截图压缩都会影响精确数值，阈值 0 只意味着在本次渲染设置下逐点完全相同。调整阈值时应在已知答案的独立样本上核验漏选情况。

## 渲染容差与本地词表

在 sampling 中可加 `"hints": ["none", "light"]`。省略时默认只有 none。给出多项时，分别验证采样几何，对每字取各模式的最低误差。这可以减少漏选，也会增加误选。不同字符可能来自不同渲染设置，不能把它当作整行的唯一字体解释。

固定字位的 run 结果可结合独立领域词表查找专名。每行一个词，不要把待测原文写回词表。

```bash
mosaiclab terms runs/initial private/words.txt --out runs/terms
```

程序遍历可编码的多字词及所有起点。所有字都要满足该行原有误差门槛。每个位置用该字的视觉权重除以字表内支持字的平均权重，再对各位置的比值取对数求和。最高分超过可尝试位置总数的自然对数时，才会建议在原首选中替换一处。terms.json 记录符合条件的词、起点、误差和分数。prediction.json 保存应用建议后的结果，原始输出不变。

这些分数基于均匀字符假设，没有做真实概率校准。领域提示和词库大小都会改变结果，已知话题的测试应独立报告。
