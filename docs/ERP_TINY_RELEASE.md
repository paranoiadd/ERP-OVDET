# 全景开放词汇小目标实验版本

本版本从基线 `75a64ef` 整理了教师伪框、区域蒸馏、全景视图、几何校正和置信度恢复模块。最新结果见[放大视图消融与配对区间](../configs/baron/ov_erp/tiny/VIEW_RESULTS.md)和[推理包用法](../configs/baron/ov_erp/tiny/VIEW_KIT.md)。历史流程可先读[三种子结果](../configs/baron/ov_erp/tiny/FINAL_RESULTS.md)，再按[复现步骤](../configs/baron/ov_erp/tiny/STUDENT_REPRODUCE.md)生成独立计划。

| 验证方案 | 新类小目标 AP | 新类小目标 AP50 | 新类 AP | 新类 AP50 |
|---|---:|---:|---:|---:|
| 原版 90k 单图，3407 | 0.903 | 3.627 | 10.541 | 27.129 |
| 贴合伪框四尺度学生 | 7.655 | 17.253 | 18.672 | 37.129 |
| 外扩上下文双模型，选择性恢复学生分数 | 9.097 | 20.831 | 25.068 | 45.407 |
| 贴合伪框双模型，轻量视图重排 | 9.297 | 21.274 | 25.000 | 45.443 |
| 贴合伪框双模型，完整候选重排 | 9.497 | 21.569 | 25.061 | 45.559 |

指标以百分数表示，除首行外均为同一 90k 起点的三个 4k 续训种子均值。双模型推理包含 YOLO-World。20.831% 对应 v2 验证集原图面积不超过 32² 像素的目标，三个种子依次为 20.861%、21.561%、20.072%。在严格 2∶1 子集改用立体角和球面 IoU 后，双模型小目标 AP50 为 13.299%。贴合伪框双模型的完整重排将同一输入的小目标 AP50 从 20.768% 提至 21.569%，按场景重采样得到的增量区间包含零。球面口径为 14.184%。这些实验共用验证集，尚未独立测定泛化性能。

## 复现入口

| 需要核对的内容 | 入口 |
|---|---|
| 训练与实验调度 | [任务设计](../configs/baron/ov_erp/tiny/README.md) · [生成计划](../tools/erp_tiny/prepare.py) |
| 伪框与视图消融 | [预算视图](../configs/baron/ov_erp/tiny/student_reproduce.json) · [四尺度](../configs/baron/ov_erp/tiny/student_four.json) |
| 双模型推理 | [推理流程](../configs/baron/ov_erp/tiny/PAIR_KIT.md) · [双模型复验配置](../configs/baron/ov_erp/tiny/teacher_series.json) |
| 球面指标与来源敏感性 | [立体角](../configs/baron/ov_erp/tiny/SPHERICAL_RESULTS.md) · [按场景复算](../tools/erp_tiny/scene_stability.py) |
| 备选方案与回退 | [额外尺度与 CLIP](../configs/baron/ov_erp/tiny/SCALE_RESULTS.md) · [纹理门控](../configs/baron/ov_erp/tiny/RING_RESULTS.md) |
| 放大视图提议、分类和截断诊断 | [独立诊断配方](../configs/baron/ov_erp/tiny/view_probe.json) · [阶段统计](../tools/erp_tiny/view_stage_report.py) |

## 如何定位一次实验

Git 保存源码、配置、测试和报告。数据集、权重、实验工作目录和账号材料沿用独立管理。本版本不新增大文件或伪框到 Git。核对输入时使用[基线资源摘要](../configs/baron/ov_erp/transfer/inputs.sha256)和[教师资源摘要](../configs/baron/ov_erp/transfer/world.sha256)。

完整工作目录是 `work_dirs/erp_tiny_20261221_1020/`。报告中指向 `work_dirs` 的链接需在配套实验目录就绪后打开。按以下顺序回查。

1. 在 `jobs.csv` 查任务名、种子、来源、权重和预测摘要。469 项 GPU 任务与 867 项本地重放分别计数，另有一行原始预测参考。
2. 对历史运行，查 `versions.json` 和 `versions/<sha256>.py`。历史代码以各自的清单为准。当前提交包含后续分析工具和诊断开关，不能用它代替所有历史运行版本。
3. 在新目录使用 `prepare.py` 展开计划，核对 `artifacts.json`、`plan.json` 与逐项配置。生成计划不会启动训练。提交前核对服务器资源和实验权限。

新增的 7 项推理见[新运行记录](../work_dirs/erp_tiny_probe_series_20261229_1354/jobs.csv)。[批量复验](../tools/erp_tiny/view_study.py)使用保存的视图，默认只启用轻量版，传入诊断目录时增加换框、重排和逐类对照。

历史精简归档 `erp_experiments.zip` 的 SHA-256 为 `218430705de7bf54c89f915c3c77bdf3954e237fe8c5468f797517d9fdc46993`。归档包含独立推理包和结果表。原始预测、数据和模型权重另行保留。解压时选择单独目录。
