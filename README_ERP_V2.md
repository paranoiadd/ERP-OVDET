# ERP-OVDET v2 标准训练基线

本项目用标准 OVDET 的 BARON Faster R-CNN R50-FPN 接入四源全景数据 v2，作为后续模块实验的起点。上游源码固定在 `d74a20c181a4f2a82eba18b2f5b195790cde1604`。本机 `OVDET-origin` 中两份有差异的 RoI 源文件已在本目录恢复为上游内容。[标准 OVDET 源码](https://github.com/wusize/ovdet/tree/d74a20c181a4f2a82eba18b2f5b195790cde1604)

2026-12-02 新增了训练可选的伪框和教师重投影。原基线配置继续作为对照。四组消融配置、数据来源、开关和本机验收结果见[模块实验记录](docs/ERP_V2_MODULES.md)。

针对 Novel AP50 的候选框、背景过滤、物体级蒸馏、小锚框和额外教师实验见[消融配置与运行指南](configs/baron/ov_erp/transfer/README.md)。入口为 `python tools/erp_ablation.py`。

全景新类小目标的三种子复验见[版本与复现说明](docs/ERP_TINY_RELEASE.md)。报告分别列出单学生、双模型和球面评估结果。

## 项目文件与构建过程

1. 从本地 OVDET 副本复制源码，并用上游 Git 对象校验。基线建立时，所有 `ovdet/` 模块、原有配置和工具与上游逐字节一致。原有文件中只有 `.gitignore` 增加了全景数据目录。后续教师裁剪的接入点记录在模块实验记录中。
2. 把 `E:/Data/Four_Datasets_merge` 复制到 `data/four_datasets_merge/`，保留 v1 与 v2 的发布目录和溯源文件。v2 的 COCO 标注通过相对路径读取 v1 的 `images/train/` 和 `images/val/`。工程目录包含实际图片，移动目录时相对关系仍成立。
3. 将本机保存的标准预训练文件复制到 `checkpoints/`。基线用 `clip_vitb32.pth` 初始化冻结的 CLIP，用 `res50_fpn_soco_star_400.pth` 初始化检测器。`ViT-B-32.pt` 是供原版 CLIP 提示词编码器读取的 JIT 权重。
4. 按 v2 类别清单的 ID 顺序用上游提示词模板生成 `data/metadata/erp_v2_clip_attn12.npy`，形状为 `71 × 512`。新增的生成脚本调用原版 CLIP 的 `encode_text_endk`，采用 Attn12 特征的逐提示词归一化、平均和逐类归一化。
5. 新增 `configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_baseline.py`，继承原来的 OV-COCO BARON R50-FPN 配置。它把训练数据、类别、文本嵌入、框缓存、评价标注和权重路径指向项目内的文件。训练继续使用标准 `DetachRPNHead`、BARON KD、平面邻域采样和原有图像增强。

## 数据与指标

| 用途 | 标注 | 图像 | 正框或有效类 |
| --- | --- | ---: | --- |
| 有监督检测 | `train_base.json`，过滤空 GT | 2,731 | 51,897 个人工框 |
| BARON 蒸馏 | `train_base.json`，保留空 GT 图 | 2,865 | 134 张图的 Base GT 为空 |
| 验证推理 | `val_full.json` | 1,228 | 同一份推理结果供两个指标使用 |
| Base AP50 | `val_base.json` | 1,228 | 38 个有正框的 Base 类 |
| Novel AP50 | `val_novel.json` | 1,228 | 18 个有正框的 Novel 类 |

类别表保留 50 个 Base、18 个 Novel 和 3 个留档类。71 个前景类别在训练数据、验证数据、文本嵌入和分类头中使用同一顺序。分类损失中 Base 类权重为 1，Novel 与留档类权重为 0，背景权重沿用 0.7。`train_base.json` 的人工正框类别和 Novel 类互斥。

验证仍沿用 v1 的图像划分。v2 发布记录了一对留在训练集和验证集两侧的 PANDORA 近重复图，ID 分别是 2053 和 4845。v1 的换缝预处理使用过原人工框，类别互斥只描述 v2 的训练正框监督。[v2 发布说明](data/four_datasets_merge/releases/v2/README.md)

## 训练入口

从 `ERP-OVDET` 根目录运行。使用能加载 MMDetection 3.x 与 `mmcv.ops` 的 PyTorch 环境。默认用于单卡，每批 2 张图，检测与蒸馏分支各 1 张。保留上游的 90,000 次迭代及验证间隔。初始学习率按上游 64 图批量的 `0.04` 线性缩放为 `0.00125`，随机种子设为 `3407`。

在遵循实验服务器规则选定空闲 GPU 后，将其编号设为 `ERP_GPU_ID`，并从该目录启动。

```bash
CUDA_VISIBLE_DEVICES="$ERP_GPU_ID" PYTHONPATH="$PWD" python -B tools/train.py \
  configs/baron/ov_erp/baron_kd_r50_fpn_erp_v2_baseline.py \
  --work-dir work_dirs/baron_r50_fpn_erp_v2_baseline
```

验证日志中记录 `Base/bbox_mAP_50` 和 `Novel/bbox_mAP_50`。评估某个已生成的模型时，从同一个根目录运行 `tools/test.py`，传入这份配置和对应权重路径。

若类别名或类别顺序变化，可重新生成分类器文本嵌入。生成脚本依赖 PyTorch、torchvision、ftfy 和上游 OVDET 环境。CPU 命令如下。

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -B tools/generate_erp_v2_embeddings.py --device cpu
```

## 本机验收

- 数据包的 5,597 个文件与来源目录的相对路径和文件大小一致。v1 图片共 4,093 张。三份权重逐文件计算了 SHA-256，与复制来源一致。
- MMEngine 已成功展开新配置。抽样解码并打包了检测、KD 和验证图像，数据加载数量分别为 2,731、2,865 和 1,228。两个评估器使用同一套 71 类 ID 映射，检查到的有效类别数为 38 和 18。
- 本机已构建标准检测器并读取 CLIP 和 SOCO 初始化权重。此次验收止于初始化和加载，完整训练与 AP50 尚待验证。

- 使用原版多来源采样器取到首个训练批次并通过预处理，检测和 KD 各 1 张。核对了载入的 SOCO 骨干参数以及 CLIP 图像和文本编码器的参数。
