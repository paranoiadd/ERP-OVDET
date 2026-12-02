# v2 实验记录 · BARON 伪框与教师重投影

2026-12-02，起点为四源全景 v2 的标准 OVDET / BARON R50-FPN 基线。第一次干预改变 KD 分支选取的区域，第二次干预改变冻结 CLIP 图像教师看到的像素及读取局部特征的位置。两项都只在训练的 `kd_batch` 中生效。[基线搭建记录](../README_ERP_V2.md)

## 四组实验如何运行

以下配置都位于 `configs/baron/ov_erp/`。四份配置已用 MMEngine 展开并与原基线逐字段核对。训练数据、采样比例、种子 3407、学习率 0.00125、90,000 次迭代、初始化权重和评价器一致，各组默认写入独立的 `work_dirs/` 子目录。

| 组别 | 配置 | `use_pseudo_boxes` | `teacher_reprojection` |
| --- | --- | --- | --- |
| 双关对照 | [modules](../configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_modules.py) | False | False |
| 仅伪框 | [pseudo](../configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_pseudo.py) | True | False |
| 仅教师重投影 | [reprojection](../configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_reprojection.py) | False | True |
| 两项同时启用 | [pseudo_reprojection](../configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_pseudo_reprojection.py) | True | True |

原来的 [baseline 配置](../configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_baseline.py) 保留为标准入口，使用原类 `BaronKD`。模块配置注册其子类 `ErpBaronKD`，两个开关位于 `model.roi_head.ovd_cfg.baron_kd`。关闭伪框时，构建模型无需打开伪框文件。在已获准的单卡实验环境，从项目根目录选一份配置运行，例如双开组使用以下命令。默认由配置指定输出目录。

```bash
CUDA_VISIBLE_DEVICES="$ERP_GPU_ID" PYTHONPATH="$PWD" python -B tools/train.py \
  configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_pseudo_reprojection.py
```

用同一验证迭代的 `Novel/bbox_mAP_50` 和 `Base/bbox_mAP_50` 做比较。以双关为参照分别计算单开增量，再比较双开相对每个单开组的变化。旧项目的 16.8%、17.7%、17.3%、18.2% 属于另一套数据与训练设置；此处四组的 v2 AP50 待测。

## 伪框怎样进入训练

1. **核对教师输入。** 使用已存的 ERP 原图、四方位立体投影和六个立方体面的原始教师预测。旧六视图融合输入经过人工标注筛选，本次从筛选前的视图候选重建。直接 ERP 的 5,479 项框和分数已与历史 MVIT 检测归档核对。三个原始预测文件各有 SHA-256，归档没有教师权重指纹。保留的记录支持从既有预测重建融合框。
2. **把原坐标对应到 v2。** 按图像内容匹配历史教师输入。在训练图上撤销已记录的水平滚动并核对解码 RGB 哈希，对齐实际文件、宽高与换缝位置。若多个历史名字来自完全相同的图，只取按文件名排序的第一项。四视图与六视图按各自产图时的朝向反投影，先应用本图的换缝，再形成平面可表示的边框。宽度超过半幅、跨越输出接缝或退化的框被剔除。
3. **形成候选。** 离线保留教师置信度 ≥ 0.7 的框。每种表示内按 IoU 0.7 做不分类的 NMS，再对跨表示、IoU ≥ 0.7 的框按置信度加权平均坐标，每种表示最多贡献一个框，融合分数取最高分。旧文件名中的 `thr0.7` 指视图匹配 IoU。本次重建另有置信度阈值，融合规则与历史成品有差异。
4. **接入 BARON。** 加载时核对全部训练图 ID、文件名及尺寸。读取该图的换缝后 COCO 框，按本次实际缩放及翻转转换到网络输入坐标。教师分数可用 `pseudo_score_thr` 再筛一次，默认 0。保留的框以候选分数 1 并入 RPN top-K 和 Base GT，再交给 BARON 原有的几何筛选、NMS、缓存和邻域采样。教师类别与 caption 不参与监督，检测分支继续只使用 `train_base.json` 中的人工 GT。[伪框模块](../ovdet/methods/baron/erp_pseudo_kd.py)

| 导出数据 | 核对结果 |
| --- | ---: |
| v2 训练图 | 2,865 |
| 匹配教师并有框 | 2,223（77.6%） |
| 历史教师未覆盖 | 642 |
| 输出伪框 | 85,838 |
| 输出中的验证图 ID | 0 |

未覆盖图继续接受原 BARON 的 RPN/Base GT 采样。每张训练图留有 `teacher_input_stems` 和 `shift_pixels_left`。单框的 `views` 记录参与融合的表示。日志中的 `pseudo_candidates_kd_batch` 是当前批次在 BARON 几何筛选及 NMS 前新增的伪框数。现有 v1 换缝预处理曾使用原人工框，数据边界详见基线说明。[训练伪框及来源摘要](../data/metadata/erp_v2_train_pseudo_146.json) · [构建工具](../tools/build_erp_v2_pseudo_boxes.py)

**随项目复建。** `data/pseudo_sources/` 内保留三份原始预测，以及 5,479 个旧图名对应的 RGB 哈希索引。原始归档的范围是旧训练集；构建工具按 v2 训练清单取交集，模型训练只读取最终的训练候选 JSON。项目中已包含运行所需的最终文件。需要审计时，可从项目根目录重新计算到一个新文件，再对照发布文件的 SHA-256 `c2f360f30edbc2f0febf958feb44f74e7403cd66d14656deeadbf9a4aad41ff8`。

```bash
python -B tools/build_erp_v2_pseudo_boxes.py \
  --output data/metadata/erp_v2_train_pseudo_146_rebuilt.json
```

独立重建已完成，使用随项目保存的原始预测和像素索引再次得到 85,838 个框，输出的 SHA-256 与上面的发布文件一致。

## 教师怎样对齐

标准 BARON 在 ERP 图上用 RoIAlign 提取每组邻域的矩形像素，送入冻结的 CLIP 图像编码器。打开重投影后，学生仍在原 ERP 特征图上提取 RoI 并生成伪词，CLIP 文本编码器仍将伪词编码为特征。改变发生在图像教师这一侧。

1. 用有效图像尺寸和区域组中心确定经纬度，在中心建立局部切平面。对送给教师的每个输出像素反查 ERP 坐标，双线性取样生成 224 × 224 视图。经度方向循环取样，有效画幅只含实际缩放后的图像。
2. 把组内每个学生框投到同一教师视图，以其曲边区域的轴对齐包络作为教师框。整组视图进入 `loss_bag`，局部 `loss_single` 按变换后的教师框读取 CLIP patch tokens。若开启 BARON 可选 attention mask，也使用同一教师坐标。基线训练设置的 attention mask 为关闭。
3. 本版本以原图严格 2:1 作为完整 ERP 的近似判据，训练集中 2,595 张满足，270 张采用原平面裁剪。即使是 2:1，若组的经度跨度超过 150°、边界离视向超过 75°，或投影范围退化，也回到原版 RoIAlign，并一并沿用平面框。2:1 是画幅假设，逐图相机标定仍未知。邻域采样继续采用原 BARON 的平面规则。

日志里的 `teacher_tangent_groups_kd_batch` 和 `teacher_planar_groups_kd_batch` 分别计实际切平面组与平面回退组。对同一段训练，将两类计数分别累加，以切平面组数除以总组数即可得到重投影占比。此次实现明确改变教师输入像素，历史 `project` 实验记录自身不足以认定经过相同的像素变换。[切平面采样与教师框映射](../ovdet/methods/baron/erp_reprojection.py) · [BARON 教师与损失接入](../ovdet/methods/baron/baron_kd.py)

## 本机验收

使用同一张 v2 训练图（ID 4）、原 SOCO 与 CLIP 权重、单卡及固定种子，经过检测分支和 KD 分支，计算前向损失并反向检查学生伪词头的梯度有限且非零。为适配 6 GB 显卡，验收工具将输入限制为 512 × 256、KD 的 RPN top-K 为 8、每个起始框最多 1 组／1 个排列、RCNN 采样数为 32。这些覆盖只存在于验收进程。以下数字均来自同一批次。

| 配置 | `loss_bag_kd_batch` | `loss_single_kd_batch` | 伪框候选 | 切平面组 / 平面回退组 |
| --- | ---: | ---: | ---: | --- |
| 原基线 | 1.309407 | 0.178333 | — | — |
| 双关 | 1.309407 | 0.178333 | — | — |
| 仅伪框 | 2.610392 | 0.356756 | 39 | — |
| 仅重投影 | 1.424561 | 0.218030 | — | 3 / 0 |
| 双开 | 2.557821 | 0.354045 | 39 | 12 / 0 |

各组的检测分支损失一致。图 7 是未被历史教师覆盖的 2:1 图，双开时得到 0 个伪框、1 个切平面组、2 个平面组。图 14 尺寸为 3840 × 2048，双开时得到 40 个伪框、0 个切平面组、7 个平面组。两张图均完成反向传播。

另用未修改的上游 `BaronKD` 做 CPU 对照，双关时两项 KD 损失和学生伪词梯度逐元素一致。从最终项目运行的 11 项回归测试全部通过。投影测试覆盖接缝、极区、水平翻转、填充、非 2:1 与大区域回退，伪框测试覆盖坐标增强、空图、身份和边界校验、候选合入及计数。单卡验收只做前向与反向，优化器未更新权重。

本机 GTX 1660 SUPER 在默认 cuDNN 混合精度路径上连双关对照也产生 NaN。本次本机验收保留 AMP，并用 `--disable-cudnn` 切换到原生卷积内核。正式实验配置保留标准 OVDET 的后端设置。以下为本机复核命令；在项目根目录运行，并确保 `PYTHONPATH` 包含该目录。

```bash
python -B -m pytest -q tests/test_erp_pseudo_kd.py tests/test_erp_reprojection.py
python -B tools/check_erp_v2_modules.py \
  configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_pseudo_reprojection.py --disable-cudnn
```
