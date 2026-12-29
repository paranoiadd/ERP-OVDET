# ERP v2 全景新类检测框校正工具

该工具处理已有检测结果，不包括检测器和原始数据。它只改动 ERP v2 词表中的 18 个新类框，保留图像编号、类别、分数、排序、检测数量和其他类别的框。训练中学到的固定参数随工具提供，无需加载训练集或手工标注。

## 准备输入

在解压目录运行示例。第一种方法只需 Python 3.9 或以上。使用原图的版本还需 NumPy 和 OpenCV。训练和重放使用的环境版本写在 `versions.json` 中。`classes.json` 按 1 到 71 列出类别和角色，其他数据集及不同编号必须先核对语义，不能直接套用这些权重。

- `images.json` 是图片索引，可以是数组或带 `images` 字段的 COCO 格式对象。每项包含 `id`、`width` 和 `height`。用原图时还需要相对于图片根目录的 `file_name`。
- `detections.json` 是 COCO 检测列表。每项包含 `image_id`、`category_id`、`bbox`、`score`。框的格式为原图像素坐标 `[左, 上, 宽, 高]`。预测分数介于 0 和 1，每图最多 100 个框，保留 Base 检测。
- 输出写到新文件。两种方式都从未经校正的检测结果开始，不能连续套用。图片需与检测器处理的原图相同，保留已经执行过的全景水平移位和标注坐标系。

## 只使用预测框和已知类信息

~~~powershell
python -B -S edge_router.py --images images.json --table edge_scene.json --predictions detections.json --output boxes_context.json
~~~

## 使用原图和标注几何

~~~powershell
python -B panorama_calibrate.py --tables . --mode sphere --coefficients projected --gate joint --images images.json --image-root images --predictions detections.json --output boxes_erp.json
~~~

单学生推理使用上面的默认来源 `student`。参数 `projected` 仅对采用球面视野角标注的训练来源迁移教师的偏移量，其余来源保留各自检测器的系数。验证时由六个横带外观和已知类分数估计混合权重，不读取图像来自哪个数据集。只有原图宽恰好为高的两倍，且切面不跨越极点时，才使用球面投影项。

| 参数 | 作用 |
|---|---|
| `--gate bands` | 只根据六个横带的图像特征确定混合权重 |
| `--gate joint` | 额外利用已知类检测分数 |
| `--mode offset` | 只校正中心位置 |
| `--mode size` | 在偏移之外加上固定尺度修正 |
| `--mode flat` | 用尺寸、分数和距边界距离适配修正量 |
| `--mode sphere` | 在 flat 上增加纬度和切面矩形投影项 |
| `--coefficients own` | 每个检测器只使用本模型在训练集上估出的参数 |
| `--coefficients teacher` | 迁移教师参数。单学生推理也可选择 |
| `--coefficients center`、`size` | 分别只在球面视野角标注来源迁移中心或尺寸参数 |
| `--coefficients planar` | 反向对照，只在平面标注来源迁移 |
| `--mode relative --coefficients teacher` | 按预测框宽高比例校正四条边 |

仅用 YOLO-World 的原始预测时增加 `--origin teacher`。如果已融合两路预测，`--predictions` 传融合结果，再附加 `--student student.json --teacher teacher.json` 两个融合前的原始检测文件。只用 CLIP 调整过学生分数时附加 `--student student.json`。这些输入必须能按图像、类别和未经改写的坐标唯一匹配到原始框。没有匹配或匹配不唯一时会报错，避免错误地使用另一种检测器的分数。

## 分数的使用位置

`--score-source auto` 复现实验默认值。角度模型（含 `sphere` 和 `flat`）的分数特征来自当前 `--predictions`，因此在 CLIP 或双模型融合之后看到的是重排后的分数。`relative` 的边界特征来自原始检测器。来源模型的已知类提示始终取自原始输入。`--score-source detector` 可统一改用重排前的分数，`--score-source output` 可统一改用重排后的分数。该选项只改变回归器读取的特征，输出置信度始终保留。

## 集成到 Python

~~~python
from panorama_calibrate import Calibrator

module = Calibrator(".", mode="sphere", gate="joint", coefficients="projected")
# bgr 为未缩放的 H×W×3 uint8 原图，rows 为这一张图的检测列表。
updated = module.image(bgr, rows)
~~~

OpenCV 默认 BGR 通道顺序。每张图调用一次，可将同一个实例用于一批图片。模块不做 NMS、置信度重排、去重或阈值筛选。对接 MMDetection 时请先将零起始的类别索引转换成 v2 的从 1 开始的类别编号，并转换 xyxy 为 xywh。

## 如何确认版本

`SHA256SUMS` 列出包中程序和参数表的 SHA-256。`edge_router.py` 和 `panorama_calibrate.py` 还会检查参数文件的哈希。解压后可用 `python -B self_check.py` 执行合成样本测试。该测试只验证依赖与接口，检测指标和来源拆分请看实验仓库的 `EDGE_RESULTS.md`。
