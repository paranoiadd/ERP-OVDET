<p align="center">
  <img src="docs/erp-ovdet.svg" width="100%" alt="ERP-OVDET · 全景开放词汇目标检测。放大视图中的交通标志为方法示意。">
</p>

<h1 align="center">全景开放词汇目标检测</h1>

<p align="center">
  <a href="#第一阶段-新类识别">第一阶段 · 新类识别</a>　·　
  <a href="#第二阶段-小目标检测">第二阶段 · 小目标检测</a>　·　
  <a href="#快速开始">快速开始</a>　·　
  <a href="#实验索引">实验索引</a>　·　
  <a href="#引用与许可">引用与许可</a>
</p>

ERP-OVDET 基于 [BARON](https://github.com/wusize/ovdet) 和 MMDetection，研究等距柱状投影（ERP）全景图中的开放词汇目标检测。第一阶段让检测器识别缺少人工框标注的新类。第二阶段聚焦远处的小目标，它们在整张全景缩放后往往只剩几个像素。

| 研究阶段 | 主要改动 | ERP-v2 验证结果 |
| :--- | :--- | :--- |
| **新类识别** | 训练时引入带类别的教师伪框，推理只用学生 | 全尺寸新类 AP50 **5.3% → 27.1%** |
| **小目标检测** | 小框引导裁剪、多尺度视图与候选筛选 | 新类小目标 AP50 **3.627% → 17.322%**（单学生） |
| **小目标检测** | 学生与 YOLO-World 联合推理，再用视图证据重排 | 新类小目标 AP50 **20.768% → 21.569%**（双模型） |

ERP-v2 验证集覆盖 **1,228 张图、873 个场景、18 个新类**。AP50 取 IoU 0.50，AP 取 0.50 至 0.95 十个阈值的均值。

## 第一阶段 新类识别

**只告诉学生物体在哪里，能让它认出新类吗？** Fresh 把无类别伪框加入 BARON 蒸馏区域，帮助学生看到更多物体。`world_full` 进一步在训练图上用 YOLO-World 查询包含新类名称的词表，把带类别的教师框用于检测训练。

| 90,000 步固定终点 | 训练时的额外监督 | Novel AP50 | Base AP50 |
| :--- | :--- | ---: | ---: |
| BARON 原始对照 | 关闭伪框与教师重投影 | 4.4% | 30.3% |
| Fresh | 无类别伪框参与区域蒸馏 | 5.3% | 30.1% |
| [world_full](configs/baron/ov_erp/transfer/world_full.py) | 教师类别与位置监督、前景补框、负样本保护 | **27.1%** | **31.8%** |

在相同训练步数下，`world_full` 相比 Fresh 的 Novel AP50 提高 **21.8 个百分点**，Base AP50 提高 **1.7 个百分点**，18 个新类的 AP50 均有提升。两组都使用种子 3407，推理仅用学生。人工正框只覆盖 Base 类，训练时额外使用了新类词表和教师预测，比较时需注明这一监督条件。

### 哪些改动带来了提升？

在 19 组独立训练的 10,000 步消融中，加入带类别的区域监督后，Novel AP50 从 **4.2% 提至 19.6%**。在此基础上增加前景补框和负样本保护，进一步达到 **22.3%**。

1. **区域分类与回归**　恢复 18 个新类的分类损失，按教师置信度调整 RoI 检测头的分类和回归权重。
2. **RPN 前景补框**　用高置信度的新类伪框补充前景标注，训练区域提议网络找出更多新类目标。
3. **负样本保护**　忽略与疑似漏标物体的候选框重叠较大（IoU ≥ 0.5）的负样本，减少把新类当作背景学习的情况。

<details>
<summary><strong>展开 10,000 步消融与三种子复验</strong></summary>

| 配置 | 实验条件 | Novel AP50 |
| :--- | :--- | ---: |
| [control](configs/baron/ov_erp/transfer/control.py) | Fresh 无类别候选对照 | 4.2% |
| [boxes](configs/baron/ov_erp/transfer/boxes.py) | 无类别候选补入 RPN，并保护负样本 | 5.6% |
| [full](configs/baron/ov_erp/transfer/full.py) | 在 `boxes` 上加入全景区域蒸馏 | 5.7% |
| [world_boxes](configs/baron/ov_erp/transfer/world_boxes.py) | 用教师定位补框并保护负样本，屏蔽新类分类损失 | 5.2% |
| [world_labels](configs/baron/ov_erp/transfer/world_labels.py) | 仅在 RoI 分支加入带类别的教师监督 | 19.6% |
| [world_full](configs/baron/ov_erp/transfer/world_full.py) | 在 `world_labels` 上加入 RPN 补框与负样本保护 | **22.3%** |
| [world_small](configs/baron/ov_erp/transfer/world_small.py) | 在 `world_full` 上再加小锚框 | 21.9% |

表中种子为 3407。`world_boxes` 与 `world_labels` 同时改变了监督分支和正样本来源，两者的差值不能全部归因于类别标签。`world_full` 没有启用 `full` 中额外的全景区域蒸馏。

用种子 3407、3408、3409 独立复验，`control` 和 `world_full` 的 Novel AP50 分别为 **(4.57 ± 0.32)%** 和 **(22.37 ± 0.40)%**（均值 ± 样本标准差）。90,000 步实验从初始权重独立训练。

</details>

[第一阶段完整结果](configs/baron/ov_erp/transfer/RESULTS.md) · [训练配置与开关](configs/baron/ov_erp/transfer/README.md) · [检测器实现](ovdet/models/detectors/erp_transfer.py)

## 第二阶段 小目标检测

重新加载第一阶段 `world_full` 的 90,000 步权重，单图推理的全尺寸新类 AP50 为 **27.129%**，但在 2,346 个新类小目标上只有 **3.627%**。第二阶段以这组预测为参照，单独研究远处物体的漏检和分类错误。

新学生用更密集的伪框和小目标引导裁剪训练 90,000 步，再用贴合物体边界的伪框续训 4,000 步。下表小目标按原图面积不超过 32² 像素划分，数值单位为 %。

| 推理方案 | Novel AP | Novel AP50 | 小目标 AP | 小目标 AP50 |
| :--- | ---: | ---: | ---: | ---: |
| 第一阶段 · `world_full` 单图 | 10.541 | 27.129 | 0.903 | 3.627 |
| 单学生 · 四尺度 | 18.672 | 37.129 | 7.655 | 17.253 |
| 单学生 · 四尺度 + 候选替换 | 18.677 | 37.133 | 7.678 | **17.322** |
| 双模型 · 重排前 | 24.964 | 45.169 | 9.071 | 20.768 |
| 双模型 · 轻量重排 | 25.000 | 45.443 | 9.297 | 21.274 |
| 双模型 · 完整候选重排 | 25.061 | 45.559 | **9.497** | **21.569** |

首行使用种子 3407。其余各行报告同一学生起点的三个续训种子均值。双模型在推理时同时使用学生和 YOLO-World。第一行与四尺度学生之间同时改变了训练和视图策略，最后三行使用相同的双模型输出，只改变分数重排方式。

> **如何看待这次提升？** 在同一双模型输出上，完整重排使新类小目标 AP50 提高 **0.801 个百分点**。按场景配对重采样的 95% 区间为 [−0.078, 3.383]，仍需独立数据验证。在 870 张严格 2∶1 的全景图上改用立体角和球面 IoU 后，同一方案的小目标 AP50 为 **14.184%**。

[查看逐种子结果与消融](configs/baron/ov_erp/tiny/VIEW_RESULTS.md) · [了解球面评价](configs/baron/ov_erp/tiny/SPHERICAL_RESULTS.md)

### 放大视图解决了什么问题？

以外扩上下文学生的 3407 号种子为例，原图 RPN 的前 1,000 个提议覆盖了 527 个新类小目标。加入放大视图后，覆盖数升至 1,721 个，但仍有 496 个目标的位置已经解码出来，最高分的前景类别却不正确。这两类损失需要分别处理。

| 阶段 | 做法 | 适用场景 |
| :--- | :--- | :--- |
| 训练 | 利用教师伪框与区域蒸馏，让学生学习小区域的语义 | 对比贴合伪框与外扩上下文 |
| 单学生推理 | 从各视图 NMS 后的第 101 至 300 名中挑选新类候选，替换原有低分框 | 希望找回被截断的候选，保持最终框数不变 |
| 双模型推理 | 汇总重叠区域的同类支持和异类竞争，只调整新类分数 | 已有融合框，希望改善排序并保留 Base 输出 |

日常复验可以先用**轻量重排**，直接读取各视图已保留的检测框。要分析筛选前的候选信息，再用**完整候选重排**。两条路径都不需要额外的图像前向计算。

## 快速开始

### 1. 选择实验阶段

**第一阶段**　使用 [消融入口](tools/erp_ablation.py) 选择 `control`、`world_labels` 或 `world_full`。按[复训说明](configs/baron/ov_erp/transfer/RESULTS.md#怎样复查)准备数据和单卡环境，区分 10,000 步筛选和 90,000 步完整训练。

**第二阶段**　在仓库根目录预览放大视图实验计划。需要 Python 和 NumPy，命令只展开实验依赖和执行顺序，不会提交 GPU 任务。

```bash
python -B tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/view_probe_series.json
```

### 2. 按目标准备环境

- **训练基线**　先按 [ERP-v2 数据与训练指南](README_ERP_V2.md) 准备图像、标注、CLIP 文本嵌入和预训练权重，再使用 [R50-FPN 基线配置](configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_baseline.py)。
- **复验已有预测**　按 [NumPy 推理说明](configs/baron/ov_erp/tiny/VIEW_KIT.md) 准备原图和放大视图的输出。仅做分数重排时无需真值。完整指标复验另需 OpenCV、pycocotools、验证标注和场景映射。

<details>
<summary><strong>展开安装步骤与 CLIP 权重准备</strong></summary>

在已有 PyTorch 的环境中，选择与 PyTorch 和 CUDA 兼容的 MMCV 构建。训练要求 MMDetection 3.x 及可用的 `mmcv.ops`。

```bash
python -m pip install openmim "mmengine>=0.6.0" ftfy
mim install "mmcv>=2.0.0rc4,<3.0.0"
mim install "mmdet>=3.0.0rc6,<4.0.0"
python -m pip install git+https://github.com/lvis-dataset/lvis-api.git
```

上游 BARON 使用 CLIP ViT-B/32。可下载[上游提供的权重](https://drive.google.com/file/d/1ilxBhjb3JXNDar8lKRQ9GA4hTmjxADfu/view?usp=sharing)，或安装 [OpenAI CLIP](https://github.com/openai/CLIP) 后导出模型参数。

```python
from pathlib import Path

import clip
import torch

Path("checkpoints").mkdir(exist_ok=True)
model, _ = clip.load("ViT-B/32", device="cpu")
torch.save(model.state_dict(), "checkpoints/clip_vitb32.pth")
```

ERP-v2 还需检测器初始化权重和配套的类别嵌入。复现实验前请对照[基线文件摘要](configs/baron/ov_erp/transfer/inputs.sha256)与[教师文件摘要](configs/baron/ov_erp/transfer/world.sha256)检查版本。

</details>

### 3. 运行消融

已有完整预测和诊断缓存时，按[批量复验步骤](configs/baron/ov_erp/tiny/VIEW_RESULTS.md#如何复现)运行 `view_study.py`。加上 `--check-only` 可先检查输入。只提供常规视图时，默认运行轻量版。传入 `--probes` 后会增加候选替换、完整重排和逐类对照。

仓库跟踪源码、配置、测试和报告。原始图像、权重及 `work_dirs/` 实验产物需单独准备，部分报告里的本地结果链接依赖配套目录。

## 实验索引

| 研究问题 | 入口 |
| :--- | :--- |
| 怎样划分 Base、Novel 和留档类？ | [数据与指标](README_ERP_V2.md#数据与指标) |
| 教师类别监督和候选补框分别带来多少提升？ | [第一阶段消融与固定终点结果](configs/baron/ov_erp/transfer/RESULTS.md) |
| 如何切换伪框、重投影和区域蒸馏？ | [模块设计](docs/ERP_V2_MODULES.md) · [迁移消融](configs/baron/ov_erp/transfer/README.md) |
| 如何复现三种子单学生与双模型？ | [单学生](configs/baron/ov_erp/tiny/STUDENT_REPRODUCE.md) · [双模型](configs/baron/ov_erp/tiny/PAIR_KIT.md) |
| 小目标在哪个阶段丢失？ | [阶段诊断](configs/baron/ov_erp/tiny/VIEW_RESULTS.md#视图诊断) · [统计脚本](tools/erp_tiny/view_stage_report.py) |
| 如何追溯实验版本和历史结果？ | [版本记录](docs/ERP_TINY_RELEASE.md) · [三种子对照](configs/baron/ov_erp/tiny/FINAL_RESULTS.md) |

## 引用与许可

本项目在 [BARON 上游实现](https://github.com/wusize/ovdet/tree/d74a20c181a4f2a82eba18b2f5b195790cde1604) 的基础上开展全景实验，保留 [OV-COCO 使用说明](configs/baron/ov_coco/README.md)。使用或再分发代码前请阅读 [S-Lab License 1.0](LICENSE)。

**Aligning Bag of Regions for Open-Vocabulary Object Detection** · CVPR 2023<br>
Size Wu, Wenwei Zhang, Sheng Jin, Wentao Liu, Chen Change Loy

[论文](https://arxiv.org/abs/2302.13996) · [补充材料](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Wu_Aligning_Bag_of_Regions_for_Open-Vocabulary_Object_Detection_CVPR_2023_supplemental.pdf)

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{wu2023baron,
    title={Aligning Bag of Regions for Open-Vocabulary Object Detection},
    author={Size Wu and Wenwei Zhang and Sheng Jin and Wentao Liu and Chen Change Loy},
    year={2023},
    booktitle={CVPR},
}
```

</details>
