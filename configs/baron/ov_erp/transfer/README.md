# ERP v2 开放词汇检测消融

目标是提高 **Novel AP50**，同时记录 Base AP50、Novel AP 和 AP75。20% 是实验目标。这里的 Novel AP50 指 `Novel/bbox_mAP_50 × 100`，全篇的差值用百分点表示。基础检测器采用 [BARON](https://arxiv.org/abs/2302.13996)，额外教师实验使用 [YOLO-World](https://openaccess.thecvf.com/content/CVPR2024/papers/Cheng_YOLO-World_Real-Time_Open-Vocabulary_Object_Detection_CVPR_2024_paper.pdf)。

## 已测结果与复现

复用旧 Fresh 9 万步权重，v2 全部 1,228 张验证图上，原生 Novel AP50 为 **5.3%**，额外用冻结 CLIP 重评分为 **9.7%**，改用 YOLO-World 给原解码框重评分为 **23.6%**。YOLO-World 单独预测为 **35.8%**。后两项有外部教师参与推理。新训练组尚未训练，单模型能否到 20% 需要按下文的同预算实验验证。[逐类结果、候选召回和验证记录](VALIDATION.md)

在 ERP-OVDET 根目录，用含验证预测缓存的完整增量包和已有 Fresh 权重可以直接复核。按下方运行说明设置单卡环境变量 `ERP_GPU_ID`。

```bash
CKPT=pseudo_words/outputs/mdef_r101_v2_gpu1/fresh/iter_90000.pth
python tools/erp_ablation.py eval control --checkpoint "$CKPT" --gpu "$ERP_GPU_ID" --world
```

去掉 `--world` 可复核原生结果，改为 `--clip` 可单独复核冻结 CLIP 重评分。以上都不更新权重。`world_*` 训练组只使用训练图的教师伪框，训练期间的验证不调用外部教师。

## 第一轮建议

1. 先用 `control` 复跑当前 FPN + Fresh 伪框组。旧日志在 1 万步为 Base 21.8%、Novel 4.7%，9 万步为 Base 30.1%、Novel 5.3%。原来关掉伪框的 9 万步基线为 30.3%、4.4%。[历史对照记录](../../../../pseudo_words/outputs/mdef_r101_v2_gpu1/comparison.md)
2. 沿用原来的无类别候选来源，先跑 `small` 和 `full_small`。有收益再拆成 `boxes`、`region`、`full` 等组。若 `small` 已经带来大部分提升，需要单独报告。
3. 允许额外教师查询 Novel 类名时，先跑 `world_full`、`world_small`、`world_partial_small`。依次比较小锚框和背景损失的增量。再用 `world_reliable_small` 检验伪标签质量问题，若有收益再拆成 `world_consensus_small` 和 `world_softloc_small`。小样本类别仍差时加跑 `world_balanced_small`。用 `world_boxes`、`world_labels` 区分额外定位信息和类别标签的作用。
4. 第一轮统一看 10,000 步。结果接近时保留到 30,000 步再判断，最终比较相同种子的 90,000 步。优胜方案与对照可换种子复验。按组单独启动，不会自动排队或占第二张卡。

## 运行

本版包括 19 组训练配置和 2 组额外推理配置。若使用增量包，先在独立目录解压并运行 `sha256sum -c ERP_TRANSFER_SHA256SUMS`。按相对路径合并到已有 ERP-OVDET 项目，已有同名文件有本地修改时先比对。两个包均含 Fresh 和 YOLO-World 训练候选，不含原始图片、v2 人工标注、预训练权重和旧 Fresh checkpoint。仅训练时选 `ERP-OVDET-transfer-v2_train_19.zip` 即可。完整包 `ERP-OVDET-transfer-v2.zip` 多一份验证预测缓存，只有 `eval --world` 和独立教师评估需要它。

在准备好 v2 数据、SOCO 和 CLIP 权重的 ERP-OVDET 项目根目录执行。下面按已有 Linux 实验环境写。先按实验室规定核对服务器、卡号、可用额度和空间，自行设置 `ERP_GPU_ID` 为当前获准的一张物理卡。已有单卡 `CUDA_VISIBLE_DEVICES` 时可省略 `--gpu`。默认种子 3407，默认输出根目录 `work_dirs/erp_transfer`。

```bash
cd /data0/longdonghai/project/ERP-OVDET
conda activate yolo-world
python tools/erp_ablation.py smoke control --gpu "$ERP_GPU_ID" --dry-run
python tools/erp_ablation.py smoke control --gpu "$ERP_GPU_ID"
```

`--dry-run` 只检查启动依赖并打印命令。`smoke` 是真实训练 4 步，关闭验证及 checkpoint，使用独立时间目录。下面以 `full_small` 为例，每次运行一条，其他组替换组名即可。

```bash
python tools/erp_ablation.py smoke full_small --gpu "$ERP_GPU_ID"
python tools/erp_ablation.py train full_small --until 10000 --gpu "$ERP_GPU_ID"
python tools/erp_ablation.py compare --step 10000
python tools/erp_ablation.py train full_small --resume --gpu "$ERP_GPU_ID"
python tools/erp_ablation.py compare --step 90000
```

- `train GROUP` 默认 90,000 步。`--until` 指定绝对停止步数，接受 10,000 的整数倍，最高 90,000。保留原有预热和 60,000、80,000 步学习率衰减。续训加载本组 `last_checkpoint` 指向的文件，支持 `--resume --until 30000`。
- 训练目录为 `<root>/<group>/seed_<seed>`。新训练遇到同名目录会退出。已有可用断点时用 `--resume`，独立复跑时改 `--root` 或 `--seed`，比较时传入同一组参数。避免同时对同一个目录发起两次续训。
- 每万步验证，保留最近两个 checkpoint 和最佳 Novel AP50 权重。`compare` 从各时间目录读取同一步完整验证记录，缺少对应迭代时显示缺失。它只比较训练期间原生推理的指标，不合并测试时额外模型的结果。
- 老 Fresh 组 RTX 4080 单卡日志中，第 1 万步含验证约 53 分钟，9 万步约 9 小时 36 分钟。新组耗时、显存待实测。旧 checkpoint 单个约 1.02 GB，按每个实验 3 份和写入余量规划磁盘。

## 组间只改哪些内容

下列训练组都保留 Fresh 无类别伪框参与原 BARON 蒸馏。RPN 是候选区域生成网络，RoI 是进入分类和回归头的候选区域。每组一份同名 Python 配置，可直接使用 MMDetection 的训练入口。

| 组名 | 对照 | 改动 |
| --- | --- | --- |
| [control](control.py) | 原 fresh_pseudo | 关闭新增模块，保留原始监督 |
| [rpn](rpn.py) | control | 把筛出的无类别框补入 RPN 前景 |
| [protect](protect.py) | control | 过滤可能属于未标目标的 RoI 负样本 |
| [boxes](boxes.py) | rpn 或 protect | 同时开上述两项 |
| [region_planar](region_planar.py) | control | 增加独立物体的 CLIP 特征蒸馏，平面裁图 |
| [region](region.py) | region_planar | 加入纬度修正和左右环绕上下文 |
| [full](full.py) | boxes 或 region | 合并 RPN、负样本过滤、全景区域蒸馏 |
| [small](small.py) | control | RPN 锚框尺度 8 改为 4，各层锚框数量不变 |
| [full_small](full_small.py) | full 或 small | 合并无类别路径与小锚框 |
| [world_boxes](world_boxes.py) | boxes | 检测分支改用额外教师的 Novel 候选与对应阈值，分类损失仍屏蔽 Novel |
| [world_labels](world_labels.py) | control | 只在 RoI 分支引入带类别的教师框，恢复 18 个 Novel 类的损失 |
| [world_full](world_full.py) | world_boxes 或 world_labels | 同时开教师标签、RPN 补框及负样本过滤 |
| [world_small](world_small.py) | world_full | 加小锚框 |
| [world_partial](world_partial.py) | world_full | 降低背景样本对 Novel 类的负向约束 |
| [world_partial_small](world_partial_small.py) | world_small 或 world_partial | 合并背景损失和小锚框 |
| [world_balanced_small](world_balanced_small.py) | world_partial_small | 按训练伪标签频次调整教师正样本分类损失 |
| [world_consensus_small](world_consensus_small.py) | world_partial_small | 仅原图和至少一个窗口共同确认的教师框作正样本 |
| [world_softloc_small](world_softloc_small.py) | world_partial_small | 只降低缩放后短边不足 32 像素的教师 RoI 回归权重 |
| [world_reliable_small](world_reliable_small.py) | world_consensus_small 或 world_softloc_small | 同时开启视图一致性筛选和小框回归降权 |

`full` 表示无类别路径三项合用。`world_full` 没有叠加物体级 CLIP 损失。所有 `world_*` 训练组都用了额外教师和目标词表，包括只取框的 `world_boxes`。请与沿用原候选来源的结果分表报告。教师漏检和误分类会影响收益。

## 模块设计与日志

**定位和背景。** 原流程把伪框放进 BARON 候选池，检测分支只收到 Base 框。[候选筛选与采样](../../../../ovdet/methods/baron/erp_regions.py) 在缩放和翻转后的坐标系工作。剔除短边小于 6 像素、面积达到图片 60%、与 Base 框 IoU ≥ 0.5 的伪框。可靠候选经 IoU 0.55 的 NMS 后每图最多留 16 个，其中为短边小于 32 像素的框预留最多 5 个位置。负样本过滤使用更宽松的候选，只把和它们 IoU ≥ 0.5 的原负样本改成忽略，保留所有已分配正样本。

| 检测分支来源 | 单视图最低分 | 至少两个不同视图最低分 | 负样本保护最低分 |
| --- | ---: | ---: | ---: |
| MDef-DETR Fresh | 0.96 | 0.85 | 0.85 |
| YOLO-World | 0.35 | 0.18 | 0.15 |

**物体级对齐。** [区域蒸馏](../../../../ovdet/methods/baron/erp_clip.py) 直接抽取筛选框对应的学生特征，复用伪词头和冻结 CLIP 文本编码器，与同一物体的冻结 CLIP 图像向量对齐。损失包含置信度加权余弦距离和物体间相似度分布的 KL 散度，后者系数 0.25、温度 0.07，总权重 0.5。窗口放大 1.35 倍，原图严格 2:1 时按纬度余弦近似局部角跨度，跨左右边缘的上下文取自另一侧。只改变教师看到的物体窗口，不修改验证框或评估几何。

**稀疏标签。** [检测器](../../../../ovdet/models/detectors/erp_transfer.py) 只在启用教师标签时解除 18 类的分类屏蔽，3 个归档类继续排除在训练损失之外。[损失权重](../../../../ovdet/models/roi_heads/baron_bbox_heads/erp_bbox_head.py) 对教师正样本的分类、回归分别乘置信度的平方根和置信度，人工框权重为 1。[部分标注损失](../../../../ovdet/models/losses/erp_partial_ce.py) 仅在背景行把 Novel 类的 softmax 分母项乘 0.1。它可能提高召回，也可能引入误报。

**类别频次。** `world_balanced_small` 根据训练教师通过置信度条件的框数计算各类的逆平方根权重。先把相对权重限制在 0.5 到 2，再按频次归一化到加权均值 1。只影响教师类别的正样本分类损失，保留原来的置信度折扣。低频类若主要是错误标签，放大其权重可能产生负收益。[各类伪框数量和权重](VALIDATION.md)

**原图与窗口一致性。** 左右两个窗口看到的内容常有重叠，重复检出同一物体时，可能也重复了相同的错误。训练集 Base 一对一匹配统计显示，原图和至少一个窗口都检出的预测匹配率为 54.1%，仅在两个局部窗口检出为 23.6%。`world_consensus_small` 在原筛选条件之上，要求教师在全景图和至少一个窗口中检出同一类别和位置，才把它补入 RPN 和 RoI 正样本。其他满足保护门槛的区域仍可被排除出负样本，代价是可能损失只在局部视图可见的小物体。

**小伪框回归。** 教师给出的类别有用时，坐标仍可能有误差。设分配到 RoI 的教师目标框在训练缩放后的短边为 `s`，`world_softloc_small` 将已有回归权重乘以 `min(1, s / 32)²`。16 像素的教师框保留四分之一回归权重。人工框、分类权重、RPN 和采样规则不变。32 是待验证的尺度假设。检查小目标 AP、Novel AP75 和 Base AP50，避免回归信号过弱。[匹配率与尺寸统计](VALIDATION.md)

观察 `pseudo_rpn_boxes`、`protected_rois`、`world_positive_boxes`、`world_positive_rois`、`softened_teacher_rois`、`region_clip_boxes_kd_batch`、`loss_region_clip_kd_batch`。教师框数与实际采样正 RoI 数不同，单批为 0 正常。后者长期为 0 时优先检查数据版本、阈值和教师覆盖。`softened_teacher_rois` 只统计回归被降权的教师正 RoI。

## 用同一个 checkpoint 复查瓶颈

```bash
CKPT=work_dirs/erp_transfer/full_small/seed_3407/iter_90000.pth
python tools/erp_ablation.py eval full_small --checkpoint "$CKPT" --gpu "$ERP_GPU_ID" --per-class
python tools/erp_ablation.py eval full_small --checkpoint "$CKPT" --gpu "$ERP_GPU_ID" --clip
python tools/erp_ablation.py eval full_small --checkpoint "$CKPT" --gpu "$ERP_GPU_ID" --world
CUDA_VISIBLE_DEVICES="$ERP_GPU_ID" python -m tools.diagnose_erp_transfer full_small "$CKPT" --images 192
```

组名要与权重对应，尤其要区分锚框尺度。普通 `eval` 不需要伪框。后两种开关互斥，结果各自在 `<root>/_eval` 下留档，单独报告额外计算量。直接复查旧 Fresh 权重时，用组名 `control` 和文件 `pseudo_words/outputs/mdef_r101_v2_gpu1/fresh/iter_90000.pth`。

- 三种评估都可以加 `--per-class`。它在本次评估目录保存最终检测结果 `detections.bbox.json` 和逐类报告 `novel_ap50.json`。报告列出 18 个有标注的 Novel 类各自的 GT 数和 AP50 百分数，没有检出框的类也参与平均。共用本轮预测，只额外执行一次 CPU 统计。先比较 `mean_ap50_percent`，再按 `per_class` 检查稀有类的变化。
- [--clip](clip_eval.py) 给每图最多 64 个不同的候选裁图，以投影后的 CLIP 图文相似度和检测头条件分类概率加权融合。只改 Novel 分数。额外使用冻结 CLIP 图像编码器。
- [--world](world_eval.py) 额外运行了 YOLO-World，使用独立的验证图片预测缓存。[匹配模块](../../../../ovdet/methods/baron/erp_world.py) 只给与教师框 IoU ≥ 0.5 的 BARON 原有解码框补充 Novel 分数。它不会加入新坐标。缓存节约重复推理，报告耗时应计入教师多视图推理。
- 为区分外部模型的贡献，在相同的类别集合、NMS 和每图上限下用 `python -m tools.eval_erp_world_reference` [单独评估教师缓存](../../../../tools/eval_erp_world_reference.py)。该命令只计算缓存的结果，不加载 BARON 权重，也不训练模型。
- 两种重评分都保留原本的阈值、NMS 和每图 100 框上限。Base 原始分数保持不变，共用的输出名额仍可能改变 Base AP。
- [诊断脚本](../../../../tools/diagnose_erp_transfer.py) 在冻结的原生检测器上检查 IoU ≥ 0.5 的 RPN 召回、把真值框直接交给分类头时的表现。默认固定种子 3407 抽样 192 张，`--images 0` 跑全部，可用 `--output` 保存新 JSON 文件。诊断结果不能当作 AP。

## 数据和研究假设

训练与评估沿用 [v2 基线](../../../../README_ERP_V2.md)。两个训练分支的人工框只读 `train_base.json`，检测分支有 2,731 张图，蒸馏分支有 2,865 张。验证在同一批 1,228 张图上分别运行 Base 与 Novel 的 CocoMetric，类别顺序固定为 71 个前景类。额外教师生成训练标签时不使用 v2 人工 Novel 框。原发布版已记录一对跨训练和验证集的近重复图，早期换缝也使用过人工框。此次保留原划分和预处理，相关数据限制仍然存在。

- **从缩放看小目标。** COCO 评估仍使用原始图片坐标。单独按验证管线 1333 × 800 等比缩放，6,403 个 Novel 框中有 3,796 个的短边小于 32 像素。这里按短边分组，与 COCO 的面积分桶不同。
- **从球面位置看畸变。** 5,778 个 Novel 框位于严格 2:1 图像，其中 101 个中心绝对纬度超过 45°。高纬修正只覆盖了很小一部分目标，单独检验与物体级对齐的增量更有意义。
- **从语义看漏检。** 旧 Fresh 9 万步权重，种子 3407 抽取 192 张图。916 个 Novel 真值框在前 100、300、1,000 个 RPN 候选中的覆盖数为 317、458、574。直接送入真值框后，199 个框的最高前景类正确，701 个框的背景概率高于 0.5，计入背景时仅 20 个框分类正确。这个诊断同时支持尝试补框与减弱错误的背景监督。

下表按特征层步幅 4、8、16、32、64，在各层离目标中心最近的网格点放置宽高比 0.5、1、2 的锚框。统计至少有一个锚框达到对应 IoU 的真值框占比。这里只看初始几何，不含边界过滤、训练分配、回归或 NMS，不能当作模型召回率。

| 验证目标 | 尺度 | IoU ≥ 0.3 | IoU ≥ 0.5 | IoU ≥ 0.7 |
| --- | ---: | ---: | ---: | ---: |
| Novel | 8 | 70.98% | 59.08% | 28.91% |
| Novel | 4 | 91.04% | 83.62% | 29.02% |
| Base | 8 | 86.64% | 71.92% | 29.01% |
| Base | 4 | 96.36% | 84.46% | 23.24% |

小锚框在宽松阈值上覆盖更多 Novel，Base 高 IoU 覆盖反而下降。因此还要看 Base AP50 和 Novel AP75。

## 文件准备与复建

已有生成文件时，训练只需要原 ERP-OVDET 环境。常规训练不加载 YOLO-World 模型。按项目根目录核对原有标注、文本嵌入、两份初始化权重和 Fresh 文件。

```bash
sha256sum -c configs/baron/ov_erp/transfer/inputs.sha256
```

如使用含验证缓存的完整包，再用 `sha256sum -c configs/baron/ov_erp/transfer/world.sha256` 核对两套教师文件。缓存位于默认被 Git 忽略的 `work_dirs` 下，仅同步源代码时需单独复制或复建。

| 路径 | 使用场景 |
| --- | --- |
| `pseudo_words/outputs/erp_v2_train_fresh.json` | 所有训练组。MDef-DETR 以 `all entities` 提示生成 110,325 个无类别框 |
| `data/metadata/erp_v2_world_train.json` | 仅 `world_*` 训练组。训练标注哈希、图片清单、尺寸及词表必须匹配 |
| `work_dirs/erp_eval_cache/world_v2_predictions.json` | 仅 `eval --world`。由验证图像像素和固定训练词表得到，采用独立的文件结构和角色标识 |

YOLO-World 使用本地 v2-X 1280 预训练权重。输入为全景原图和左右各占宽度 58% 的重叠窗口，过滤窗口内侧截断框。相同类别的框按 IoU 0.55 融合，每个视图只计一次。教师查询 71 类加空白提示，少量类别使用更具体的英文别名，映射见[生成脚本](../../../../tools/build_erp_world_teacher.py)。训练文件记录全部原始预测，检测分支只选 18 类 Novel。验证缓存由[独立工具](../../../../tools/cache_erp_world_eval.py)遍历 `v1/images/val` 生成，不读取验证标注。

如需自行复建，在已准备好 YOLO-World、MMYOLO、对应本地文本模型及预训练权重的环境中，设置 `YW` 为 YOLO-World 项目根目录。下列两条命令独立运行。文件已存在时脚本拒绝覆盖，可用 `--output` 指定新文件。首次运行会逐图缓存，重启同一命令可复用已完成图。

```bash
YCFG="$YW/configs/pretrain/yolo_world_v2_x_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py"
YCKPT="$YW/weights/yolo_world_v2_x_obj365v1_goldg_cc3mlite_pretrain_1280ft-14996a36.pth"
YTEXT="$YW/openai/clip-vit-base-patch32-projection"
CUDA_VISIBLE_DEVICES="$ERP_GPU_ID" python -m tools.build_erp_world_teacher \
  --repo "$YW" --config "$YCFG" --checkpoint "$YCKPT" --text-model "$YTEXT"
CUDA_VISIBLE_DEVICES="$ERP_GPU_ID" python -m tools.cache_erp_world_eval \
  --repo "$YW" --config "$YCFG" --checkpoint "$YCKPT" --text-model "$YTEXT"
```
