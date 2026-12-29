# 复现全景小目标单学生实验

[三种子结论与误报取舍](FINAL_RESULTS.md) · [双模型后处理包](../../../../work_dirs/erp_tiny_20261221_1020/pair_kit.zip) · [双模型逐框验证](../../../../work_dirs/erp_tiny_20261221_1020/pair_validation.csv)

[最新小目标结果与成本](SCALE_RESULTS.md) · [尺度和双模型推理包](../../../../work_dirs/erp_tiny_20261221_1020/resolution_kit.zip) · [开关与示例](RESOLUTION_KIT.md) · [全量复验](../../../../work_dirs/erp_tiny_20261221_1020/resolution_validation.csv)

[主结果](RESULTS.md) · [新类框校正说明](CALIBRATION_KIT.md) · [包含训练和推理依赖的配方](student_reproduce.json) · [三种子校正对照](RAY_RESULTS.md)

## 只对现有预测做校正

若已有运行输出，可跳过训练。解压[独立推理包](../../../../work_dirs/erp_tiny_20261221_1020/calibration_kit.zip)，在解压目录先执行 `python self_check.py`。只需 NumPy、OpenCV、原图、图片索引与预测。指定的输出路径必须尚不存在。

~~~powershell
python -B panorama_calibrate.py --tables . --images images.json --image-root images --predictions detections.json --output student_bands.json --mode sphere --coefficients projected --gate bands
~~~

`--gate joint` 在外观特征之外使用已知类置信度。两种方式从同一份未做几何校正的预测出发。输出不包含额外教师。若原始检测有多个来源，须按[融合结果的输入约定](CALIBRATION_KIT.md)传入对应支路。独立推理包不会训练检测器、恢复截断前的候选或重新推断视图。

## 生成带依赖的单卡训练计划

在 ERP-OVDET 项目根目录准备。`prepare.py` 只生成计划和参数文件，未提交作业。`--only` 选中最终输出后，依赖解析会带入训练集补充伪框、90k 加密伪框与小框引导裁剪、4k 续训、独立重载验证、原始多视图推理和保护式选框。相同的上游任务只保留一份。已有 90k 结果若要复用，需要同时核对训练来源、配置、任务标识、权重摘要和历史清单。单独拷贝权重不足以通过实验校验。

| 要研究的变化 | 3407 末步标识 | 含义 |
|---|---|---|
| 保持裁剪 | `sel_r_keep_protected` | 4k 期间继续小框引导裁剪 |
| 回到整图 | `sel_r_whole_protected` | 只改为整图训练 |
| 恢复训练图片 | `sel_r_frames_protected` | 回整图并恢复被过滤的有监督图片 |
| 区域蒸馏 | `sel_rb_tight_protected` | 整图训练并加入贴合小伪框的区域 |
| 空间错位 | `sel_rb_shift_protected` | 保持预算，把蒸馏区域移开 |
| 外扩上下文 | `sel_rb_context_protected` | 使用扩大的区域 |

3408、3409 的编号放在 `_protected` 之前，例如 `sel_rb_tight_3408_protected`。这三个种子仅控制 4k 续训。只运行一条路径得到 6 个任务，共用一个起点的全部 18 条路径共 74 个任务。若只要原始多视图，直接选择对应的 `y_whole_band_joint`、`yb_tight_band_joint` 等。

~~~powershell
$tables = 'work_dirs/erp_tiny_20261221_1020'
$dest = 'work_dirs/erp_tiny_local_plan_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$stop = [DateTimeOffset]::Now.AddDays(2).ToString('o')
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/student_reproduce.json --only sel_r_whole_protected sel_rb_tight_protected --out $dest --sector-table "$tables/sector_prior.json" --box-table "$tables/box_models.json" --quality-table "$tables/quality.json" --stop $stop
~~~

`--stop` 是有时区的调度截止时间。示例留出两天用于生成计划与核对配置，实际提交前应按可用时段设置。输出包含 `plan.json`、`artifacts.json`、各项 `settings` 和固定校准表。全套数据、环境、初始权重、启动方式与排队限制见[运行说明](README.md)。新版接入依赖 47 个运行源码文件。已完成的 469 个任务各自保留原始清单和历史版本，不要把新版清单写回旧目录。

## 训练与重放的界限

在原始 469 项队列中，训练、原生重载及多视图检测在 122 完成。`ad_` 的截断前重选和 `ag_` 的几何校正使用这些任务保存的真实候选在本机重放。升级后的 `sel_` 路径把同一个选框函数接入 MMDetection 推理，已验证本地计划和纯 Python 数值逻辑。它在本批任务中没有单独提交到 GPU。几何校正独立处理已有预测，便于和多视图、选框、训练模块逐项消融。

- 历史主线按 `r_frames → y_frames_band_joint → ad_y_frames_band_joint_protected → ag_student` 追踪，`ag_student_bands` 为只按外观混合的结果。恢复图片和继续裁剪要使用不同实验名。
- 整图对照按 `r_whole → y_whole_band_joint → ad_y_whole_band_joint_protected → ag_whole_bands` 追踪。
- 蒸馏方案按 `rb_tight → yb_tight_band_joint → ad_yb_tight_band_joint_protected → ag_rb_tight_bands` 追踪。`shift`、`context` 有同样的配对链。
- 三组 `rb_` 在图像、初始模型、续训预算、重载、选框名额和几何参数一致的条件下比较。计划中的名称与重放时的目录可用[映射表](bag_geometry.json)核对。

已收齐输入和固定表时，在本机运行以下检查。第一步会先复现已有的整图对照，并核对预测文件，然后再处理蒸馏分支。机器上需要与实验相同的 v2 数据路径。

~~~powershell
$d = 'work_dirs/erp_tiny_20261221_1020'
python -B tools/erp_tiny/view_series.py $d --return-bags --complete
python -B tools/erp_tiny/bag_geometry.py $d --complete
python -B tools/erp_tiny/bag_effects.py $d --complete
~~~

每个输出保留相同的 Base 框和图内总框数。仅选择不同观看区域的实验需另外比较前向数、像素预算、总命中和固定误报预算下的命中。双模型或额外 CLIP 的结果要另表报告。

## 复现贴合伪框的四尺度结果

[四尺度配方](student_four.json)包含上面的 74 个任务和每个续训分支两项完整的放大视图导出。选择一条路径即可，不需重跑整张表。以下命令生成独立计划，不会启动训练或占用服务器显卡。

~~~powershell
$d = 'work_dirs/erp_tiny_20261221_1020'
$out = 'work_dirs/four_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$stop = [DateTimeOffset]::Now.AddDays(2).ToString('o')
python -B tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/student_four.json --only sel_rb_tight_protected vb_tight_band_joint zb_tight_band45 --out $out --sector-table "$d/sector_prior.json" --box-table "$d/box_models.json" --quality-table "$d/quality.json" --stop $stop
~~~

该命令已在本地以过期截止时间验证过任务展开，依次包含教师训练伪框、90k 主训练、4k 贴合伪框续训、原生重载、预算视图、受保护选框、2 和 3 倍、4.5 倍八个任务。每张图最终使用四个独立尺度。为适应已有流水线，独立导出的三项视图任务可能重复执行部分计算，不能把 4,912 次直接当成重建所有缓存的实际成本。

得到 GPU 预测、视图历史、图片索引和固定表后，可在项目目录导出补充部分。`--images` 只需要图片列表，程序不读取验证标注来决定候选。原始视图导出的尺寸、顺序、种子和权重哈希都会核对。以下命令以新跑的 `$out` 和已解压的 [resolution_kit.zip](../../../../work_dirs/erp_tiny_20261221_1020/resolution_kit.zip) 为例，输出必须尚不存在。

~~~powershell
$kit = 'work_dirs/resolution_inference'
$images = 'data/four_datasets_merge/releases/v1/images/val'
python -B tools/erp_tiny/collect_detail.py $out --images "$d/panorama_images.json" --job rb_tight --output "$out/extra_rb_tight.json"
python -B "$kit/tools/erp_tiny/resolution_infer.py" --tables $kit --images "$d/panorama_images.json" --image-root $images --protected "$out/sel_rb_tight_protected/predictions.bbox.json" --extra "$out/extra_rb_tight.json" --output "$out/student_four.json"
~~~

在历史输出上，`collect_detail.py` 对 `rb_tight`、`student` 和 `rb_context` 三条路径导出的额外框分别为 31,472、29,386 和 31,428 个，与带完整实验依赖的 `resolution_export.py` 逐字节一致。3408 和 3409 的任务名在 `_protected` 前加种子，`vb_` 和 `zb_` 在末尾加种子。选择四尺度以外的消融开关见[推理包说明](RESOLUTION_KIT.md)。

## 直接复现三种子双模型

[双模型独立推理包](../../../../work_dirs/erp_tiny_20261221_1020/pair_kit.zip)同时包含方向先验、教师视图融合、几何校正、分数恢复和补框。可用它从原始学生预测与教师缓存开始，省略中间融合文件。教师须为验证推理缓存，不能用训练伪框代替。原始 GPU 预测与图片不在推理包中。下列命令在项目根目录运行，使用 3407 外扩上下文的历史路径，`$kit` 指向解压目录。

~~~powershell
$d = 'work_dirs/erp_tiny_20261221_1020'
$kit = 'work_dirs/pair_inference'
$images = 'data/four_datasets_merge/releases/v1/images/val'
python -B "$kit/tools/erp_tiny/pair_check.py"
python -B "$kit/tools/erp_tiny/pair_infer.py" --tables $kit --images "$d/panorama_images.json" --image-root $images --native "$d/rb_context_check/predictions.bbox.json" --student "$d/yb_context_band_joint/predictions.bbox.json" --protected "$d/ad_yb_context_band_joint_protected/predictions.bbox.json" --world work_dirs/erp_eval_cache/world_v2_predictions.json --recovery confident --output "$d/context_3407_example.json"
~~~

在不同种子上更换三个对应学生输入。每个种子的具体路径见[已核实的 9 个组合](../../../../work_dirs/erp_tiny_20261221_1020/pair_validation.csv)中 `native`、`student`、`protected` 三列。需要复验较宽松的误报限制时，换成 `--recovery anchor` 并使用新输出名。若按第一节生成新计划，`--only sel_rb_context_protected` 即可加入预算学生和原生检测依赖。历史 `ad_` 使用缓存重放得到，新版 `sel_` 已本地验证依赖和算法，尚未在 122 上复验完整 MMDetection 路径。

## 在完整工作目录核验分析

下面的评估依赖完整原始数据、标注及已核对的预测，发布的精简结果包只提供表格、记录、代码和冻结参数。以下操作均为已有输出的本地计算。

~~~powershell
$d = 'work_dirs/erp_tiny_20261221_1020'
python -B tools/erp_tiny/scale_complement_replay.py $d --panel main --complete
python -B tools/erp_tiny/scale_complement_replay.py $d --panel seeds --complete
python -B tools/erp_tiny/scale_effects.py $d --complete
python -B tools/erp_tiny/scale_confidence_replay.py $d --complete
python -B tools/erp_tiny/scale_guard_replay.py $d --complete
python -B tools/erp_tiny/support_effects.py $d --panel confidence
python -B tools/erp_tiny/support_effects.py $d --panel guard
python -B tools/erp_tiny/teacher_resolution_replay.py $d --panel main --complete
python -B tools/erp_tiny/teacher_resolution_replay.py $d --panel transfer --complete
python -B tools/erp_tiny/teacher_resolution_replay.py $d --panel four --complete
python -B tools/erp_tiny/teacher_confidence_replay.py $d --complete
python -B tools/erp_tiny/teacher_series.py $d --complete
python -B tools/erp_tiny/teacher_effects.py $d
python -B tools/erp_tiny/small_crossings.py $d
python -B tools/erp_tiny/slot_audit.py $d
python -B tools/erp_tiny/view_coverage.py $d
~~~

如需复验整体后处理包，执行 `resolution_kit.py`、`resolution_validate.py`、`pair_kit.py` 和 `pair_validate.py`，每个脚本均以 `$d` 为位置参数。前两项中的比较需要已有的三份额外视图预测。`teacher_series.py` 先从原始学生、全图和教师视图重新生成已核实的 3407 恢复图片对照，逐框相同后才继续其他分支。

## 在相同放大视图排查漏检

[诊断配方](view_probe.json)只为定位新类小框在哪个阶段消失。它和 469 项已完成的队列分开，以下只生成计划。已在 122 用同一份 3407 权重完成普通预算视图与诊断两次推理，1,228 张图的最终预测和分视图缓存分别逐字节相同。不要向原始实验目录写入新计划。

~~~powershell
$d = 'work_dirs/erp_tiny_20261221_1020'
$probe = 'work_dirs/erp_tiny_probe_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$stop = [DateTimeOffset]::Now.AddDays(2).ToString('o')
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/view_probe.json --out $probe --sector-table "$d/sector_prior.json" --box-table "$d/box_models.json" --quality-table "$d/quality.json" --stop $stop
~~~

保留全部六项。前三项是训练集补充伪框、90k 和 4k 训练，后面依次为原生重载、普通预算视图和同一配置打开 `save=view_stages`。完整调度会再次训练。若只需增加诊断，应先在新目录核验并复用已完成的上游任务和权重，保留普通预算视图作为同权重对照。按卡数和磁盘规则核实后再提交。仅在两份推理结束后运行下列本地统计。

~~~powershell
python -B -X utf8 tools/erp_tiny/view_stage_report.py $probe
~~~

[观测代码](../../../../tools/erp_tiny/proposals.py)在原图和放大带上保存 RPN 前 100、300、1,000 的共同来源，回归后未筛选的框，以及保持分数阈值 0.01 和 NMS IoU 0.5 的前 1,000 和前 100 项。后两组前缀必须相同。回归后未筛选的类别取 71 个前景分数的最大项，多类 NMS 可能保留其他类别。不能把它当成允许任意标签的召回上限。

[统计程序](../../../../tools/erp_tiny/view_stage_report.py)核对权重摘要和检测文件，要求开关前后最终预测逐字节一致，实际 1,228 幅图共 3,402 个视图。输出 `probe_rb_context_stages/view_stage_counts.csv` 按原生、放大和并集列出 GT 的覆盖数。`any25`、`any50` 忽略类别，`correct50` 要求同类，RPN 无类别。各阶段按每个真值框能达到的最大 IoU 计算覆盖，一个预测可能覆盖多个真值，这些数值不能当作 COCO AP 或一对一命中数。


### 三种子扩展

[两种学生的对照计划](view_probe_series.json)共 26 项。前六项和单种子配方完全一致。共用教师伪框和 90k 权重，每种学生各做三次 4k 续训、原生重载、普通预算推理和诊断推理。已有权重时，须先核对每次训练的输入、权重摘要和对应的普通推理记录，复用部分单独保存来源，避免重复训练。每个诊断只和相同权重、配置、种子、视图的非诊断预测比较。

例如可在前述准备命令中把配方替换为 `view_probe_series.json`，指定新的输出目录。只想展开贴合伪框学生的一个种子时，同时加上 `--only yb_tight_band_joint_3408 probe_rb_tight_stages_3408`。统计时指定对应名称。

~~~powershell
python -B -X utf8 tools/erp_tiny/view_stage_report.py $probe --job probe_rb_tight_stages_3408 --reference yb_tight_band_joint_3408
~~~

除各阶段覆盖统计外，`view_stage_paths.csv` 从最终输出往前回查，每个真值框只计一次。先排除一对一命中和同类重叠却未匹配的情况，再依次查融合前各视图的前 100、101–300、301–1,000、阈值和 NMS 前最高分类别、仅几何位置合格的回归框、RPN 等级。`view_stage_transitions.csv` 保留相邻阶段和原图与放大图两边都有、仅单边有及两边均无的数量。阶段差异不能单独证明某项改动会带来多少 AP。

3407 的诊断缓存实际为 141,550,089 字节。为允许完整回收，只有明确启用 `save=view_stages` 的指定预算视图推理才允许顶层 `view_stages.npz` 最高 245 MiB。其他文件仍限 95 MiB。客户端按本地计划确定上限并复核缓存摘要，归档仍不包含权重。
