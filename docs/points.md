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
