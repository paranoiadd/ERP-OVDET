# 全景纬度带纹理与几何校正

[主结果](FINAL_RESULTS.md) · [预先冻结的模型和试验选择](ring_gate.json) · [训练留出场景](../../../../work_dirs/erp_tiny_20261221_1020/ring_holdout.csv) · [三个种子对照](../../../../work_dirs/erp_tiny_20261221_1020/ring_replay.csv) · [类别与场景命中](../../../../work_dirs/erp_tiny_20261221_1020/ring_hits.csv) · [场景配对变化](../../../../work_dirs/erp_tiny_20261221_1020/ring_effects.csv) · [逐框复验](../../../../work_dirs/erp_tiny_20261221_1020/ring_validation.csv)

## 为什么试这个模块

原版双模型校正在外扩上下文学生的三个种子上有明显的来源差异。从教师与学生原始融合 `mix` 到 `bands`，pandora 的小框 IoU 0.50 平均命中由 137.7 变成 261.7，indoor 却由 55.7 变成 43.3。两者验证图均为 1920 × 960，单靠图像宽高区分不了。下面只改变给几何回归参数分配的概率，试验基线已包含 `confident` 补框和分数恢复。该假设来自验证集观察，属于探索性实验。

## 如何工作

[特征实现](../../../../tools/erp_tiny/ring_style.py)从上下两极分别向赤道按归一化图高分六段，靠近极区时取样更密。每段选四条完整扫描线，计算水平循环差分、垂直差分、亮度、对比度和边缘比例。十二段得到 156 个统计量。局部纹理部分对整数像素的水平循环平移不敏感。原方案另有 102 个在 192 × 96 缩略图上计算的外观量，拼接为 258 维。模型只读取图像像素，输出四组回归专家的权重。推理不读取来源字段、文件名、验证集标签或新类标注。

[拟合脚本](../../../../tools/erp_tiny/fit_ring.py)沿用有 Base 框的 2,731 张训练图及其来源信息。使用按场景固定留出的 528 张图选择最小对数损失方案，之后用全部 2,731 张重新拟合。使用 70 轮直方图梯度提升树，每棵树最多 8 个叶节点，随机种子 3407。通过留出集和重拟合输入逐项检查[数组推理](../../../../tools/erp_tiny/ring_gate.py)概率，最大允许误差为 10⁻¹²。未使用验证图像的来源标签拟合或挑选门控。

| 分类器与输入 | 对数损失 ↓ | 正确数 / 528 | indoor / 135 | pandora / 313 |
|---|---:|---:|---:|---:|
| 原有线性纬带 | 0.5032 | 409 | 58 | 281 |
| 树模型，原有纬带 | 0.4747 | 417 | 58 | 285 |
| 树模型，原有纬带与方向差异 | 0.4604 | 421 | 67 | 284 |
| 树模型，原有纬带与中低纬纹理 | 0.4283 | 422 | 67 | 279 |
| 树模型，只有扫描线纹理 | 0.4647 | 405 | 61 | 273 |
| 树模型，原有纬带与全部纹理 | **0.4195** | 421 | 69 | 276 |

## 检测结果

固定原始检测器、融合、权重、基类输出、预算视图、类别词表和每图总名额。原始融合与保护后的学生预测在两条支路使用同一概率表，之后按原方法恢复分数。几何位置会影响互证与补框，因此最终新类的入选内容也可能变化。每行均为三种子平均。

| 校正模式 | 小目标 AP | 小目标 AP50 | Novel AP | Novel AP50 | 小目标命中 50 / 75 | indoor 命中 50 | 122 误报上限命中 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 默认 `linear` | 9.097 | **20.831** | 25.068 | 45.407 | 928.3 / 458.0 | 44.3 | 382.3 |
| 原特征换树 `bands` | 9.061 | 20.507 | 25.079 | 45.590 | 925.7 / 453.0 | 41.3 | 368.0 |
| 增加纬度带纹理 `combined` | **9.136** | 20.610 | **25.162** | 45.471 | 928.0 / 442.0 | 43.0 | 368.0 |

`combined` 的小目标 AP50 为 20.607%、21.326%、19.897%。在缩放后短边不足 8 像素的目标中，IoU 0.50 平均多命中 1.3 个，IoU 0.75 从 71.7 降至 58.3。360datasets 的小目标 IoU 0.75 命中从 72.3 降到 60.3。即便训练来源判断更准，也不能保证每个局部框的偏移都更准确。原有 `linear` 仍是以低误报和小目标 AP50 为主的推荐组合，`combined` 只作为消融候选。

相对原线性门控，组合纹理的标准 Novel AP 增量为 +0.094 [−0.051, 0.254] 个百分点，小目标 AP50 增量为 −0.221 [−0.865, 0.243]。相对相同树模型只用原特征，增加纹理后小目标 AP50 为 +0.103 [−0.290, 0.492]。三组区间均包含零，不能认定变化稳定。

## 在完整缓存目录复算

先准备 [原有独立双模型输入](STUDENT_REPRODUCE.md)。以下命令在项目根目录运行，使用已完成的上游推理。拟合使用 scikit-learn 1.4.2。冻结参数的推理只需 NumPy、OpenCV 及项目内的推理代码。实验配置为本目录 `ring_gate.json`，已有拟合参数为工作目录下的同名文件，二者用途不同。

~~~powershell
$d = 'work_dirs/erp_tiny_20261221_1020'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -X utf8 tools/erp_tiny/ring_cache.py $d --split train
python -B -X utf8 tools/erp_tiny/fit_ring.py $d
python -B -X utf8 tools/erp_tiny/ring_cache.py $d --split val
python -B -X utf8 tools/erp_tiny/ring_replay.py $d
python -B -X utf8 tools/erp_tiny/ring_effects.py $d
python -B -X utf8 tools/erp_tiny/ring_validate.py $d
~~~

在另一个空输出位置单独运行 3407 的双模型后处理。令 `$kit` 指向已解压且通过自检的 [pair_kit.zip](../../../../work_dirs/erp_tiny_20261221_1020/pair_kit.zip) 根目录。脚本使用现有表格和学生、教师的真实缓存，不会训练或调用 GPU。改为 `--method bands` 可只替换分类器并关闭扫描线纹理对结果的影响。回到默认组合时使用 [pair_infer.py](../../../../tools/erp_tiny/pair_infer.py)。

~~~powershell
$kit = "$d/pair_8cc7927b7444"
$images = 'data/four_datasets_merge/releases/v1/images/val'
python -B tools/erp_tiny/ring_pair.py --tables $kit --gate-model "$d/ring_gate.json" --method combined --images "$d/panorama_images.json" --image-root $images --native "$d/rb_context_check/predictions.bbox.json" --student "$d/yb_context_band_joint/predictions.bbox.json" --protected "$d/ad_yb_context_band_joint_protected/predictions.bbox.json" --world work_dirs/erp_eval_cache/world_v2_predictions.json --output "$d/texture_example_3407.json"
~~~

## 球面复核

仅取严格 2∶1 的 870 幅图，按立体角不超过 16 平方度筛选 1,019 个新类小目标，并按球面 IoU 评估。原线性门控、原特征树门控、增加扫描线纹理的树门控，三种子小目标 AP 依次为 5.741%、5.594%、6.035%，小目标 AP50 为 13.299%、13.068%、13.201%。组合纹理相对线性门控的小目标 AP 变化为 +0.294 [−0.129, 0.864] 个百分点，AP50 变化为 −0.099 [−1.196, 0.455] 个百分点。这里的差值先用未舍入结果计算。球面评估不改变当前推荐。

[严格全景定义](SPHERICAL_RESULTS.md) · [全部计算值](../../../../work_dirs/erp_tiny_20261221_1020/angular_summary.csv) · [三种子配对区间](../../../../work_dirs/erp_tiny_20261221_1020/ring_effects.csv)

独立命令行已分别复算两种树门控和三个种子的六个组合。每次 1,228 张图，合计 696,154 个预测框，图像与类别逐项对齐，最大分数差和最大坐标差均为 0。以上只验证在同一批原始输入上能复现后处理，不代表其他场景的精度。
