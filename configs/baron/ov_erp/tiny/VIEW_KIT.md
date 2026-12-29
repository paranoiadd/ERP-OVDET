# 使用已有视图复核全景小目标分数

这一步接在原有检测和多视图融合之后。输入来自同一幅全景、同一个学生权重，使用 ERP-v2 的 71 类词表。仅调整新类分数，保留每个框的位置、类别、顺序和所有 Base 分数。重排不生成新框。若上游使用了 YOLO-World，完整方法仍是双模型推理。

在独立目录解压后使用 Python 3.9 或更高版本及 NumPy。普通路径需要已保存的原图输出、放大视图输出和待重排的列表。无需真值、训练权重或额外的图像前向。

~~~bash
python -B tools/erp_tiny/view_kept.py --images images.json --classes target_ids.json --predictions paired.json --native native.json --windows windows.npz --output reranked.json
~~~

| 参数 | 格式 |
|---|---|
| `--images` | JSON 列表，每项至少有整数 `id`、`width`、`height`，原图尺寸以像素计 |
| `--classes` | 包内的 `target_ids.json`。也可以直接使用项目的 `sector_prior.json`。程序读取其中的 `novel` 数字列表 |
| `--predictions` | 已融合的 COCO 检测列表，包含 `image_id`、`category_id`、`score`、`bbox`，最后一项按左、上、宽、高排列。每张图至多 100 个框 |
| `--native` | 同一个学生原图单次前向的 COCO 检测列表，保留方向先验和几何校正之前的输出 |
| `--windows` | 学生 `combo_nested_budget_band_joint` 的 `windows.npz`。数组 `rows` 每行由图像 ID、从 0 起的视图编号、从 1 起的类别 ID、分数、原图 x1、y1、x2、y2 组成。每个视图最多 100 个 |
| `--output` | 新的 JSON 文件名，父目录需存在。已有文件将被保护 |

项目内的贴合伪框学生示例，种子 3407。用项目实际实验目录替换下面的 `D`。双模型输入需先按原有双模型实验生成。

~~~powershell
$D = 'work_dirs/erp_tiny_20261221_1020'
python -B tools/erp_tiny/view_kept.py --images "$D/panorama_images.json" --classes "$D/sector_prior.json" --predictions "$D/td_rb_tight_confident/predictions.bbox.json" --native "$D/rb_tight_check/predictions.bbox.json" --windows "$D/yb_tight_band_joint/windows.npz" --output reranked.json
~~~

外扩上下文学生把三个输入路径中的 `tight` 换成 `context`。种子 3408 对应 `td_rb_tight_3408_confident`、`rb_tight_3408_check` 和 `yb_tight_band_joint_3408`。切换种子时三者一起更换。

## 单张图调用

传入原图与各细节视图的同一轮输出即可，无需在部署时写入大缓存。每个细节数组是未补齐的 N × 6 浮点数，列为类别、分数和原图上的 x1、y1、x2、y2。按网络输出的视图编号排序，不含原生视图。无检测的分支用空列表。传入的 `paired` 和 `native` 都只包含该张图片。

~~~python
import json
from pathlib import Path
from tools.erp_tiny.view_kept import revised

novel = set(json.loads(Path("target_ids.json").read_bytes())["novel"])
result = revised(paired, native, detail_arrays, width, height, novel, image_id)["evidence"]
~~~

## 消融

- 默认 `--mode evidence` 将同类邻域的支持与异类竞争共同计入分数。输入框和视图框先外扩半个原生输入像素。重叠权重在 IoU 0.30 至 0.70 之间线性增加，再按视图归一化。以原生缩放后的短边为准，16 像素以内保留全部影响，达到 40 像素则不调整。概率的赔率最多翻倍或减半。
- `identity` 保留输入，`native` 只用原生视图，`permuted` 在图内打乱更新量，`negative` 只保留负的净更新，`positive` 只保留正的净更新，`protected` 让更新随原分数增大而减小，原分数达到 0.5 后保持不变。
- 另一个入口 `view_evidence.py` 使用完整的 `view_stages.npz`，把 `--native` 和 `--windows` 替换为 `--stages`，并可用 `--stages-sha256` 验证文件。它读取阈值筛选之前的候选和 RPN 置信度。两个入口的默认方法所用候选不同。

该步骤只适用于约定的视图布局和词表。请保留输入版本与图像索引，检查三份预测是否共享学生权重。不同权重的文件即使格式相同，程序也无法只凭坐标识别错配。
