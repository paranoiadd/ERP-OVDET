# 新类边界校正与场景信息

[主结果](RESULTS.md) · [单学生推理前的分数与筛选](CALIBRATION_RESULTS.md) · [双模型](DUAL_RESULTS.md) · [CLIP 局部复核](VISUAL_RESULTS.md) · [球面评估](SPHERICAL_RESULTS.md)

## 同一批框能否定位得更准

在 ERP v2 的 1,228 张验证图上，保留预测类别、分数、顺序和每图数量，**只移动新类预测框的四条边**。下表均以固定的第 90,000 步或继续微调 4,000 步的末次权重为输入。学生用多视图分流和 Base 保护，末次微调种子为 3407。不同推理成本分行报告。

| 推理输入和校正方式 | Novel APₛ | AP50ₛ | Novel AP50 | Novel AP | Novel AP75 | 小框命中 50 / 75 |
|---|---:|---:|---:|---:|---:|---:|
| 学生，未校正 | 3.351 | 10.506 | 33.157 | 13.288 | 7.483 | 731 / 219 |
| 学生，单套学生参数 | 4.116 | 12.457 | 34.282 | 14.622 | 9.448 | 780 / 225 |
| 学生，单套教师参数 | 4.844 | 15.189 | 36.083 | 16.077 | 12.073 | 773 / 117 |
| 学生，由图中已知类选择教师参数 | 5.136 | 14.787 | 36.379 | 16.903 | 13.421 | 808 / 275 |
| 学生，由六个横带的外观选择教师参数 | 5.659 | 15.078 | 36.497 | 17.264 | 14.286 | 819 / 310 |
| 学生，外观与已知类联合选择 | **5.480** | 14.943 | 36.413 | 17.210 | 14.461 | 816 / 310 |
| 学生再加 CLIP，联合选择 | 5.690 | 15.459 | 37.067 | 17.509 | 14.682 | 816 / 310 |
| 仅 YOLO-World，联合选择 | 3.682 | 10.188 | 38.214 | 20.697 | 20.245 | 378 / 171 |
| 学生与 YOLO-World 融合，未校正 | 3.459 | 12.012 | 41.539 | 18.068 | 12.470 | 732 / 221 |
| 融合，按各自的单套参数校正 | 5.562 | 16.044 | 44.106 | 22.524 | 20.049 | 792 / 181 |
| 融合，外观与已知类联合选择 | 6.431 | 17.025 | 44.594 | 23.748 | 22.779 | 817 / 345 |
| 融合再加 CLIP，联合选择 | **7.041** | **18.258** | **45.344** | **24.095** | **23.078** | 817 / 345 |

AP 为 COCO 的 0.50 到 0.95 十个 IoU 阈值平均，AP50 和 AP75 分别只用一个阈值。APₛ 采用原图面积不超过 1,024 像素² 的新类标注，命中数按相同尺寸组的 2,346 个 GT 和同类一对一匹配计算。小框命中数按实例计，AP 还受类均值、排名和多个阈值影响。CLIP 在同一个预测集合上重新打分。没有单独计入额外教师或 CLIP 计算的学生路径只需原图与学生输出。上表的学生、双模型和仅教师三组各自保留 Base AP50 35.006、38.414 和 29.980。

教师参数来自对训练集预测的回归。单学生推理不加载教师，仍使用过教师生成的伪框和训练期的新类词表。没有使用验证集 GT 来推理。整个开发过程中多次对照同一验证集，结果都属于验证集探索，不能视为独立测试或严格无新类监督。

[单模型](../../../../work_dirs/erp_tiny_20261221_1020/edge_single.csv) · [双模型](../../../../work_dirs/erp_tiny_20261221_1020/edge_dual.csv) · [CLIP 输入](../../../../work_dirs/erp_tiny_20261221_1020/edge_visual.csv) · [参数迁移](../../../../work_dirs/erp_tiny_20261221_1020/edge_transfer.csv) · [场景主对照](../../../../work_dirs/erp_tiny_20261221_1020/edge_scene_main.csv) · [更换输入](../../../../work_dirs/erp_tiny_20261221_1020/edge_scene_transfer.csv) · [校正与 CLIP](../../../../work_dirs/erp_tiny_20261221_1020/edge_scene_visual.csv) · [外观对照](../../../../work_dirs/erp_tiny_20261221_1020/style_results.csv)

## 校正了什么

1. **把位置偏差和尺寸偏差拆开。** 用有 Base 标注的 2,731 张训练图，在类别相同、IoU 至少 0.5 时按分数贪心一对一匹配，得到学生 38,310 个、教师 21,198 个正例。学习左右边相对预测宽度、上下边相对预测高度的偏差。特征为常数、换算到 1333×800 缩放规则后的短边对数、长宽比对数、来源模型原始分数、小框权重、分数与尺度交互和四个边界距离。用逆类别频次平方根加权，Huber 阈值 0.04、岭惩罚 16，迭代重加权 8 次，单边修正限制在框尺寸的 12.5%。融合框按原始类别和坐标匹配回唯一的来源框。
2. **查明统一修正的风险。** 在学生输入上，只改中心 APₛ 为 4.032，只改尺寸为 3.423，一起改为 4.116。固定未匹配预测框原有的 COCO 尺寸过滤面积，仍有 4.096。统一改用教师系数时，全尺寸 AP 上升，但小框的高 IoU 命中损失明显，不能只比较 AP50。
3. **按场景选择参数。** 训练集的四个来源分别学习一套回归系数，样本越少越往零修正收缩，系数倍率为 n/(n+128)。用 50 个 Base 类在图中分数不低于 0.1 的最大值，经带岭惩罚的多项逻辑回归，得到四个混合权重。教师系数可以迁移给学生，混合权重始终由当前设备实际运行的检测器计算。
4. **只给选择器看图像外观。** 将原图按面积插值缩到 192×96，水平方向计算相邻亮度差时首尾相连。每个横带聚合 17 个数，包括颜色、对比度、明暗区域和水平垂直梯度等。比较全图均值、六个横带、横带加已知类三种输入。拟合用训练图自己的均值和标准差。按训练留出集的对数损失预先选定联合作为主对照。仅用横带在部分验证集指标上更好，因此同时保留。
5. **诊断来源依赖。** 来源标签只用于训练或标注为诊断的 `known`、`excluded` 对照。可部署的门控不读取图像编号、来源名、文件路径或原始分辨率来决定权重。训练留出的 528 张图，已知类、全图外观、分带外观、分带加已知类分别判断正确 403、379、409 和 435 张。这是来源识别能力，不能代替目标检测 AP。

单学生由未校正切换到已知类混合，IoU 0.5 下新找回 91 个、丢失 14 个小框，净增 77 个。分来源分别为 pandora +78、OSV +5、360datasets −3、indoor −3。提升集中在特定标注来源。把所在来源排除在系数训练之外的诊断得到 APₛ 3.117，不能据此声称已经泛化到新数据集。

[位置和尺寸](../../../../work_dirs/erp_tiny_20261221_1020/edge_geometry.csv) · [训练残差](../../../../work_dirs/erp_tiny_20261221_1020/edge_train_sources.csv) · [分来源新增和丢失](../../../../work_dirs/erp_tiny_20261221_1020/router_counts.csv) · [边界拟合](../../../../tools/erp_tiny/fit_edge_regression.py) · [场景拟合](../../../../tools/erp_tiny/fit_edge_scene.py) · [横带描述](../../../../tools/erp_tiny/scene_style.py)

## 不确定性和独立核验

按来源内的 873 个场景配对抽样 2,000 次，区间取第 2.5 和 97.5 百分位。只做单学生联合校正，相同输入 APₛ 增量为 2.129 [1.727, 4.030]，Novel AP 增量为 3.922 [3.474, 4.541]。把选择依据从已知类换成联合输入，APₛ 继续增加 0.344 [0.132, 0.544]，Novel AP 增加 0.307 [0.099, 0.457]，AP50 增加 0.034 [−0.086, 0.228]。双模型从联合选择再加 CLIP，Novel AP 增加 0.347 [0.137, 0.486]。这些区间描述给定权重下的场景变化，未校正多重比较，也没有覆盖从头训练的方差。

训练集和验证集分别有 2,865、1,228 张图。已核对图像编号、原始文件和解码像素哈希、导出文件名、导出文件哈希和场景组，跨集合交集均为零。此检查不能排除语义近似的场景。对 15 组基础边界回归输入合计 1,654,550 个预测，使用独立实现重算坐标和标准 COCO 指标。验证用完整 `val_full.json` 限定 18 个 Novel 类，保留 COCO 默认 `maxDets=[1,10,100]`。训练表只使用 `train_base.json` 中的 50 个已知类。

[分割与图像核查](../../../../work_dirs/erp_tiny_20261221_1020/edge_split_bytes.json) · [独立坐标核验](../../../../work_dirs/erp_tiny_20261221_1020/edge_validation.csv) · [标准 COCO 核验](../../../../work_dirs/erp_tiny_20261221_1020/router_official.csv) · [标准 AP 区间](../../../../work_dirs/erp_tiny_20261221_1020/standard_intervals.csv) · [标准 AP 配对差](../../../../work_dirs/erp_tiny_20261221_1020/standard_effects.csv) · [小目标配对差](../../../../work_dirs/erp_tiny_20261221_1020/comparisons/ad_y_frames_band_joint_protected_vs_st_student_joint_scene.json)

## 对已有预测直接推理

在项目根目录执行。输入为每图至多 100 个、原图像素单位 COCO xywh、类别编号 1 到 71 的 JSON 列表。保留分数，不重复 NMS。第一条只依赖 Python 标准库，第二条还需要 NumPy 和 OpenCV。输出文件必须使用新名称。`edge_images.json` 只有编号和图像尺寸，`panorama_images.json` 还含图片文件名。

~~~powershell
$D = 'work_dirs/erp_tiny_20261221_1020'
$P = "$D/ad_y_frames_band_joint_protected/predictions.bbox.json"
python -B -S tools/erp_tiny/edge_router.py --table "$D/edge_scene.json" --images "$D/edge_images.json" --predictions $P --output "$D/pred_base_context.json"
python -B tools/erp_tiny/panorama_calibrate.py --tables $D --images "$D/panorama_images.json" --image-root data/four_datasets_merge/releases/v1/images/val --predictions $P --mode relative --gate joint --output "$D/pred_joint.json"
~~~

双模型将 `--predictions` 换为融合后的文件，另传 `--student` 和 `--teacher` 指向融合前原始检测。复核过的学生也要传 `--student` 才能恢复复核之前的置信度。来源必须能按类别、图像和坐标唯一回溯，坐标已被别的模块改写时需要先恢复原始输入。每个校正模块从同一份未校正输入开始，不要串联重复校正。[已知类入口](../../../../tools/erp_tiny/edge_router.py) · [外观入口](../../../../tools/erp_tiny/panorama_calibrate.py) · [对应输入和来源](edge_router.json)

## 再现消融

以下命令适用于已有检测分支、训练期 Base 预测、方向筛选和 CLIP 缓存的实验目录。脚本校验来源和配置，`--complete` 还检查预设对照是否齐全。`edge_views.json`、`edge_scene.json`、`scene_style.json` 在配置目录是对照表。实验目录中的 `edge_model.json`、`edge_scene.json`、`scene_style.json` 存放拟合参数。

~~~powershell
$D = 'work_dirs/erp_tiny_20261221_1020'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -Bu tools/erp_tiny/fit_edge_regression.py $D
foreach ($p in 'single','dual','visual') {
  python -Bu tools/erp_tiny/edge_replay.py $D --panel $p --complete --export self
}
python -Bu tools/erp_tiny/edge_audit.py $D --complete --image-bytes
foreach ($p in 'geometry','transfer') {
  python -Bu tools/erp_tiny/edge_controls.py $D --panel $p --complete
}
python -Bu tools/erp_tiny/fit_edge_scene.py $D
foreach ($p in 'main','transfer','visual') {
  python -Bu tools/erp_tiny/edge_scene_replay.py $D --panel $p --complete
}
python -Bu tools/erp_tiny/router_verify.py $D --complete
python -Bu tools/erp_tiny/fit_scene_style.py $D
python -Bu tools/erp_tiny/fit_scene_style.py $D --prepare-validation
python -Bu tools/erp_tiny/scene_style_replay.py $D --complete --export joint
python -Bu tools/erp_tiny/router_study.py $D --complete --style --official
python -Bu tools/erp_tiny/router_series.py $D --complete --style
python -Bu tools/erp_tiny/edge_effects.py $D --complete
~~~

## 从相对边界校正到按标注几何选择参数

[几何校正主结果及复算步骤](RAY_RESULTS.md) · [推理工具说明](CALIBRATION_KIT.md) · [下载带参数表的推理包](../../../../work_dirs/erp_tiny_20261221_1020/calibration_kit.zip)

同一批学生框由相对边界校正改为按标注几何混合的角度校正，APₛ 从 5.480 提高到 6.721，标准 AP 从 17.210 提高到 18.223。三次续训的 APₛ 平均差为 +1.281 [0.943, 2.047]。上述历史结果保留原有口径。

## 阴性对照，借助原图边缘微调框

边框是否正好落在可见轮廓上，可能提供几何模型遗漏的局部信息。为检查这一假设，在训练集 51,897 个 Base 框上独立扰动中心和对数尺寸。沿每条边的法线采样 19 个位置，每处提取 9 个颜色梯度、方向一致性和覆盖特征。边界附近用原图双线性采样。2∶1 图允许水平绕回，垂直方向保持边界像素。以同一两层隐藏网络预测四条边的归一化偏移，逐边上限为边长的 18%。只提供 7 维尺寸、方向和纬度信息的对照不看像素。

在训练划分内部留出 10,209 个合成框，平均 IoU 从 68.023% 升至 71.265%，达到 0.75 的比例从 22.177% 升至 36.174%。但在真实的 Base 留出正匹配上，学生 7,732 个框平均 IoU 从 74.190% 降至 72.536%，教师 4,298 个框从 73.807% 降至 72.677%。合成噪声与真实检测残差存在差异。

固定最终几何校正结果，只移动新类框，保留分数和 Base。实际验证集上的点估计如下。

| 输入 | 原 APₛ | 半步 APₛ | 全步 APₛ | 限小框 APₛ | 原 AP | 半步 AP | 全步 AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ag_student` | 6.721 | 6.629 | 6.275 | 6.578 | 18.223 | 17.993 | 16.977 |
| `ag_focus` | 6.525 | 6.581 | 6.251 | 6.446 | 18.492 | 18.379 | 17.170 |
| `ag_dual` | 7.970 | 8.059 | 7.637 | 7.859 | 24.875 | 24.260 | 22.409 |
| `ag_clip_dual` | 8.716 | 8.803 | 8.258 | 8.555 | 25.259 | 24.649 | 22.763 |

没有一组的全步校正能同时保住 APₛ 和 AP。保留合成扰动、几何输入、反向、半步、限小框及打乱预测的消融代码，推荐设置关闭本模块。验证输入使用无标注的图像索引，图像、预测、参数和缓存均绑定摘要。框位置和特征缓存只用于这组独立分析。

[训练留出结果](../../../../work_dirs/erp_tiny_20261221_1020/contour_holdout.csv) · [四组输入七种处理](../../../../work_dirs/erp_tiny_20261221_1020/contour_results.csv) · [边缘特征](../../../../tools/erp_tiny/contour.py) · [单元测试](../../../../tests/test_erp_tiny_contour.py)

~~~powershell
$d = 'work_dirs/erp_tiny_20261221_1020'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python -B tools/erp_tiny/contour_train_data.py $d
python -B tools/erp_tiny/fit_contour.py $d
python -B tools/erp_tiny/contour_cache.py $d
python -B tools/erp_tiny/contour_replay.py $d --complete
~~~
