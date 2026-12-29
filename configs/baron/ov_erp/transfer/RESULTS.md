# ERP v2 全景开放词汇检测实验结果

2026 年 12 月 18 至 19 日在 122 单卡完成 19 组消融、4 次追加训练、1 次完整训练和 11 次独立推理。[实验总表](../../../../work_dirs/erp_transfer_gpu3_20261218_1000/EXPERIMENTS.md)与[逐次记录](../../../../work_dirs/erp_transfer_gpu3_20261218_1000/all_runs.csv)按实际执行顺序保存在实验目录。[方案说明](README.md)和[早期验证](VALIDATION.md)保留了训练前发布的内容，本页补充新训练结果。

## 结果与适用范围

所有数字均为 ERP v2 的 1,228 张验证图上的百分数。主指标 Novel AP50 对 18 个新类取宏平均。Novel AP 对 IoU 从 0.50 到 0.95 的十个阈值取平均。推理只用检测器，每图最多保留 100 个预测。

| 实验 | 训练步数 | Novel AP50 | Base AP50 | Novel AP | Novel AP75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 历史 Fresh | 90,000 | 5.3 | 30.1 | 2.0 | 1.1 |
| [world_full](world_full.py) 固定终点 | 90,000 | **27.1** | **31.8** | 10.5 | 5.4 |
| world_full 验证集选优 | 70,000 | 28.0 | 33.3 | 11.0 | 6.0 |

以上两次完整训练均使用种子 3407，历史 Fresh 在另一张同型号卡上完成。固定终点的 Novel AP50 和 Base AP50 分别提高 **21.8 和 1.7 个百分点**。重新加载末次权重得到 Novel AP50 27.129%，与历史原生预测逐类对照，18 类均有提升。90,000 步的两个固定模型按图片配对重采样 2,000 次，Novel AP50 差值的 95% 区间为 +20.47 到 +23.84 个百分点。[曲线和权重](../../../../work_dirs/erp_transfer_gpu3_20261218_1000/standard/STANDARD.md) · [逐类、尺寸、纬度和边缘诊断](../../../../work_dirs/erp_transfer_gpu3_20261218_1000/standard/DIAGNOSTICS.md)

**额外监督需单独列明。** world_full 在训练图上用 YOLO-World 查询包含 Novel 类名的目标词表。把筛选出的带类别伪框用于 RoI 分类和回归，补充 RPN 前景并保护可能漏标的负样本。检测训练只使用 Base 人工框。此方案允许训练阶段使用新类名称、教师定位与类别，适用于有额外教师的开放词汇实验。严格限制训练期新类词表时，应单列下面的无类别候选路线。

## 10,000 步消融与复验

| 对照 | Novel AP50 | 观察 |
| --- | ---: | --- |
| control → boxes → full | 4.2 → 5.6 → 5.7 | 沿用 Fresh 无类别候选，依次加入 RPN 补框和负样本保护、全景区域蒸馏 |
| region_planar → region | 4.7 → 4.1 | 在独立区域蒸馏中增加纬度校正和环绕上下文，未观察到整体提升 |
| world_boxes | 5.2 | 使用教师定位，屏蔽新类分类损失 |
| world_labels → world_full | 19.6 → 22.3 | 从带类别的教师 RoI 监督出发，再加入 RPN 补框与负样本保护 |
| world_full → world_small | 22.3 → 21.9 | 小锚框未改善主指标 |

上表使用种子 3407。world_boxes 和 world_labels 的正样本来源与使用分支不同，两组差值包含多项变化。额外教师类别监督是这轮最明显的改进来源。world_full 没有开启额外的全景区域蒸馏。三个种子 3407、3408、3409 的 control 与 world_full 平均 Novel AP50 分别为 4.57 ± 0.32 和 22.37 ± 0.40，误差为样本标准差。[19 组完整消融](../../../../work_dirs/erp_transfer_gpu3_20261218_1000/ANALYSIS.md) · [同卡复验](../../../../work_dirs/erp_transfer_gpu3_20261218_1000/repeat/REPEAT.md)

## 怎样复查

在 122 项目根目录使用 yolo-world 环境。按当前有效额度、卡的占用和可用空间核验获准设备后设置 `ERP_GPU_ID`。以下命令使用已训练的末次权重，评估输出写入新的时间目录。改用 `best_Novel_bbox_mAP_50_iter_70000.pth` 可加载验证集选出的模型。

```bash
cd /data0/longdonghai/project/ERP-OVDET
conda activate yolo-world
D=work_dirs/erp_transfer_gpu3_20261218_1000/standard/runs/world_full/seed_3407
python tools/erp_ablation.py eval world_full --seed 3407 --gpu "$ERP_GPU_ID" \
  --checkpoint "$D/iter_90000.pth" --per-class --root work_dirs/erp_transfer_recheck
```

独立复训时选空的输出目录。完整训练从原始初始化开始，未从首轮 10,000 步权重续训。

```bash
python tools/erp_ablation.py train world_full --seed 3407 --gpu "$ERP_GPU_ID" \
  --until 90000 --root work_dirs/erp_transfer_retrain
```

筛选、选优和复验共用同一验证集。图片重采样区间只刻画给定两个模型时的验证图片抽样波动。原数据的近重复图和基于框的换缝预处理仍然存在。长程单种子结论尚未在独立测试集验证。
