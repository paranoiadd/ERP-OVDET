# ERP v2 全景小目标实验

[三种子结论与误报取舍](FINAL_RESULTS.md) · [双模型后处理包](../../../../work_dirs/erp_tiny_20261221_1020/pair_kit.zip) · [双模型逐框验证](../../../../work_dirs/erp_tiny_20261221_1020/pair_validation.csv)

[最新小目标结果与成本](SCALE_RESULTS.md) · [尺度和双模型推理包](../../../../work_dirs/erp_tiny_20261221_1020/resolution_kit.zip) · [开关与示例](RESOLUTION_KIT.md) · [全量复验](../../../../work_dirs/erp_tiny_20261221_1020/resolution_validation.csv)

[末步结论](RESULTS.md) · [单学生复现与可选模块](STUDENT_REPRODUCE.md) · [几何校正和三种子复验](RAY_RESULTS.md) · [推理工具说明](CALIBRATION_KIT.md) · [球面小目标复核](SPHERICAL_RESULTS.md) · [局部视觉复核](VISUAL_RESULTS.md) · [校准与截断](CALIBRATION_RESULTS.md) · [外部教师](DUAL_RESULTS.md) · [全宽视图与分辨率对照](DETAIL_RESULTS.md) · [同权重推理对照](endpoints.json) · [推理与纬度消融](INFERENCE_RESULTS.md) · [首轮筛选结果](SCREEN_RESULTS.md) · [三种子复验结果](REPEAT_RESULTS.md) · [完整训练配方](fresh.json) · [消融原理与评估口径](DESIGN.md) · [微调复验](repeat.json) · [纬度训练](latitude.json) · [弱纬度三种子对照](mild.json) · [推理组合](combined.json) · [跨尺度投票](votes.json) · [定位一致性重排](stability.json) · [五视窗投影](projection.json) · [按场景选倍率](scene.json) · [微调权重同预算对照](warm_views.json) · [恢复整图训练](return_full.json) · [历史选优对照](selected.json) · [窄窗口教师](micro.json) · [Base 多尺度缓存](base_views.json) · [已知类分数校准](quality.json) · [首轮配置](screen.json) · [推理](inference.json) · [小锚框](detail.json) · [训练图片恢复](recover.json) · [当前实验记录](../../../../work_dirs/erp_tiny_20261221_1020/RUNS.md) · [上一轮长程结果](../transfer/RESULTS.md)

## 从已有预测复现边界校正

直接使用[独立推理工具](../../../../work_dirs/erp_tiny_20261221_1020/calibration_kit.zip) 和[参数说明](CALIBRATION_KIT.md)。用原图时建议从 `--mode sphere --coefficients projected --gate joint` 开始，小目标优先可切到 `--gate bands`。先运行 `python self_check.py`。工具只做推理后校正，不含检测器、图片或原始检测文件。[分开报告单学生、双模型和 CLIP 的结果](RAY_RESULTS.md)。

[定位实验与命令](EDGE_RESULTS.md) 中按推理成本分别报告单学生、双模型与 CLIP 复核结果。仅根据已知类检测调整新类边界可用 [edge_router.py](../../../../tools/erp_tiny/edge_router.py)，只依赖 Python 标准库。有原图时用 [panorama_calibrate.py](../../../../tools/erp_tiny/panorama_calibrate.py) 做分带外观或角度校正。两者都能直接处理 COCO 检测文件，适配 v2 从 1 开始的类别编号。

- [基础回归消融](edge_views.json) 与 [中心、尺度拆分](edge_controls.json) 定位统一回归的收益与风险。
- [场景分组](edge_scene.json)、[推理来源映射](edge_router.json) 和 [外观对照](scene_style.json) 固定每个输入的来源，防止把双模型结果报成单学生。
- [角度与球面特征](ray_views.json) 用相同预测比较中心偏移、尺度校正、普通几何特征、球面投影特征和回归参数的来源。

## 要回答的问题

固定 world_full 的 90,000 步权重，先看提高图像采样密度能找回多少小目标。再用相同的 4,000 步微调预算，检查新增训练伪框、窗口增强、训练分辨率和 RPN 正样本分配各自的作用。对六组做配对种子复验，再从相同的 SoCo 初始化重训不同的伪框和裁剪组合。训练和单次推理可以独立开关。

沿用 ERP v2 的 2,865 张训练图和 1,228 张验证图。训练人工监督只用 Base 框，沿用上一轮允许教师查询 Novel 类名并产生带类别伪框的条件。筛选和复验均使用同一套验证图。数据存在近重复和按框换缝的已知限制，不能据此声称跨缝目标或独立测试集的增益。

### 评估约定

- 固定参照为 90,000 步的 world_full，种子 3407。训练消融优先与相同种子、相同迭代数的 t_control 比。70,000 步是历史验证选优点，单独标识。
- 主要比较 **Novel APₛ** 及 **Novel AP50ₛ**，用 pycocotools 的原图面积小目标区间，前者跨 10 个 IoU 阈值，后者固定 IoU 为 0.50。同步报告 Novel AP50、Base AP50、Novel AP 和 AP75。若两项小目标 AP 均改善，优先复验整体 Novel AP50 和 Base AP50 跌幅各不超过 1 个百分点的方案，按 APₛ、AP50ₛ 顺序比较。其余方案单列取舍。
- 另按原生验证输入 1333 × 800 等比例缩放后实际整数宽高，固定短边 <8、8 到 <16、16 到 <32、≥32 像素四组。无论实验用什么分辨率都不重新分组。相同类别、IoU ≥ 0.50 的一对一匹配数除以真值数是命中率。该指标便于看数量变化，无法惩罚所有误检，不能替代 AP。原图面积和缩放后短边的定义不同。
- 对原生及放大整图，记录分类前的 RPN 前 100、300、1000 个候选中，能以 IoU ≥ 0.50 覆盖新类目标的比例。最终类别无关覆盖率和同类命中率分开看。回归会改变框的位置，因此三者不要求单调。窗口和整图的计算量也单独说明。
- 学生检测器每图至多 100 框，按类别做阈值 0.50 的 NMS，分数阈值 0.01。位置校准仅在固定输出上重新排序，校准后不重新应用分数阈值。模型主表限同一学生检测器。使用外部教师的验证集预测、窗口子集回放以及训练集伪框生成分别记录。离线合并耗时只包括读入后的 CPU 合并。

## 实验顺序与可切换因素

| 比较 | 受控变量 | 观察 |
| --- | --- | --- |
| n90、s15、s20、s30 | 同一权重，长边上限为 1333、2000、2666、3999 | 整图推理分辨率的作用 |
| flat2、belt2 | 三个宽度为 1/2 的等高窗口 | 两种窗口位置与水平边界策略的合并影响 |
| belt2、belt3 | 中间 45% 高度，宽度与窗口数均变化 | 分辨率和计算量的取舍 |
| pad2、visible2、flat3 | 固定位置填充、单侧可见 80%、普通四窗 | 边界预测保留的影响 |
| lat_native、lat_focus、lat_flat、lat_cut | 相同像素数的纬度重分配和裁剪 | 单次前向能否保留小框 |
| e_pair15、e_cap3、e_ctx、e_flat2 | 直接读图，单模型双尺度或多窗 | 复查离线收益和总耗时 |
| warmup | 八步单卡，强制尝试窗口与高分辨率 | 检查梯度、损失、伪框、裁剪是否生效 |
| t_control、t_high | 只改变检测分支训练尺度 | 原生验证能否保留增益 |
| t_random、t_flat、t_focus | 随机、按小框引导、再启用水平环绕 | 小目标采样与边缘上下文 |
| teacher、t_dense | 只在训练图运行额外四窗教师，新增可用伪框 | 有无额外小目标监督 |
| warm_detail、t_detail、t_dense_detail | 两个独立的 P2 预测尺度 | 检查候选覆盖率和小目标 AP |
| t_recover、t_dense_recover | 教师有可靠监督的无 Base 图 | 伪框来源和额外图片是否互补 |
| base_probe、base_views | 训练集多尺度学生检测 | Base 框预测质量能否迁移给新类 |
| micro_probe、micro、t_micro、t_micro_focus | 追加两种倍率的训练教师，保留此前可靠框 | 教师看到更清楚的细节是否提升学生端小目标 AP |
| t_assign | RPN 最低匹配 IoU 调为 0.08，只给每个真值补最佳锚框 | 小目标正样本分配 |
| t_dense_focus、t_dense_high、t_mix、t_dense_mix | 伪框、引导裁剪和高分辨率的组合 | 是否互补、是否损伤大目标 |

后续分组可从单独的配方展开，重复依赖只会出现一次。`repeat.json` 在相同 90k 起点上复验 3408 与 3409，加上首轮 3407，共 3 个微调种子。`latitude.json` 做训练映射和验证映射的交叉对照。`combined.json` 复核按分辨率切换视图和赔率校准，并对照相同微调权重下的不同推理。`votes.json` 用固定 90k 权重测量三尺度和两尺度定位投票。`selected.json` 单列历史验证选优的 70k 权重。

`fresh.json` 从同一 SoCo 开始，分别训练 `f_dense_focus` 与 `f_dense`，按原始 `world_full` 学习率和日程运行 90,000 步。每万步保存压缩验证预测，保留最新两个常规权重和按 Novel AP50 选优的权重。`_check` 独立加载固定末步，`_align` 与 `_vote` 分别复测双尺度和三尺度。`curve.py` 比对标量日志并复算各验证点的预测，历史基线缺少早期的逐框预测，只有日志精度的数值放在带 `log` 的列中。

可运行参数由 [training.py](../../../../tools/erp_tiny/training.py)、[views.py](../../../../tools/erp_tiny/views.py) 与 [experiment.py](../../../../tools/erp_tiny/experiment.py) 从 [world_full.py](../transfer/world_full.py) 构建。微调从相同模型权重重置优化器，学习率 0.00015，前 250 步预热，在 70% 和 90% 处乘 0.3，取末步评价。普通窗口按 0.5 概率尝试，缺少可用目标时保留整图。检测分支改变，BARON 蒸馏分支保持全图。

中段选取依据是训练集的小目标中心分布。仅对严格 2:1 图启用水平环绕，这是一项几何假设。窗口在原图像素中裁剪，推理时过滤人工切边框。训练时按可见比例选择人工框和伪框。按照标准 COCO 单矩形约定，真正跨越原始经度接缝的框不能展开为横跨整张图的巨框。局部推理有意减少高纬覆盖，须同时比较与整图合并后的结果。

[SAHI](https://arxiv.org/abs/2202.06934) 给出切片推理与训练的先例，[SNIPER](https://proceedings.neurips.cc/paper_files/paper/2018/hash/166cee72e93a992007a89b39eb29628b-Abstract.html) 研究了按区域选择尺度的训练。这里验证的是在 ERP 几何、双分支蒸馏和带类别伪框条件下的增量。本文没有据此认定方法首创。

## 准备和复核

在项目根目录运行以下 CPU 命令。第一条只打印配置，第二条只生成新队列文件、参数预览和源码哈希清单，会自动加入所需的训练集教师导出。包含上下文推理的队列还会在新目录生成 context_all.json。按场景决策会额外生成 scene.json。这两个文件是冻结统计表，和 configs 下的同名队列配置用途不同。

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/combined.json --only i_r_ctx
$StopAt = [DateTimeOffset]::Now.AddHours(8).ToString('o')
python -B -X utf8 tools/erp_tiny/prepare.py --only t_control t_dense_mix --seed 3408 --out work_dirs/erp_tiny_example --stop $StopAt
~~~

`settings/<任务>.json` 仅是预览。实际队列使用本机授权检查模块 `ops_local.py`、脚本哈希清单和已核实的服务器输出软链接。运行时读取 `plan.json`，由服务器端工作进程为每个任务单独建立目录，生成 `<任务>/settings.json` 并选择物理卡。使用独立目录和有效的截止时间，不复用已有输出。操作凭据只保留在本机。

原队列在 Windows 项目根目录通过 `python -Bu -X utf8 tools/erp_tiny/dispatch.py --tag erp_tiny_20261221_1020` 启动，连接 in122 的同名项目。复验要使用新队列名，并按实验室权限与用卡条件执行。启用共现表的所有 `_ctx`、`_odds` 和 `_scene` 配置均需要将新目录中的 `context_all.json` 放在服务器本轮输出根目录。`combo_scene` 还要求一并放置新目录的 `scene.json`。单独在 CPU 上运行 `python -B -X utf8 tools/erp_tiny/frozen_context.py <输出根目录>` 也能导出或验证。

- [dispatch.py](../../../../tools/erp_tiny/dispatch.py) 读取本地 plan.json，按顺序提交。运行中的队列有互斥锁。只在门户核对通过、卡上没有任何进程、可用空间足够时启动。上一位使用者退出后观察 60 秒，期间有人上卡或采样中断都重计。同一队列在已核实的正常退出后可直接接下一项。若有其他账号后来上卡又先行退出，持续确认只有本任务运行满 60 秒后恢复直接接续。监测通道重连后也重新核实独占时间。
- [worker.py](../../../../tools/erp_tiny/worker.py) 使用一张物理卡，逐次核验代码哈希，保留 settings.json、manifest.json、实际展开配置、控制台、指标、权重校验值和退出记录。每次提交都先于上一项结果归档。日志和预测同步回本机，权重保留在 122。只要遇到外来进程就放弃本次启动，保留尝试记录。
- [teacher.py](../../../../tools/erp_tiny/teacher.py) 只读训练集图像、旧训练伪框和固定教师。原有可靠框不变，新窗口支持的弱框可升级，新增框使用单窗 0.35 或多窗 0.24，新增框短边限 2 到 <40。教师输出写入本次实验目录，原数据不被覆盖。
- [audit.py](../../../../tools/erp_tiny/audit.py) 在模型输出完成后读取验证标注，按类别复算并对照训练日志。小目标命中率差值以图片为单位配对重采样 2,000 次。该区间不含模型随机种子的差异。

~~~powershell
$D = 'work_dirs/erp_tiny_20261221_1020'
python -B -X utf8 tools/erp_tiny/audit.py $D
python -B -X utf8 tools/erp_tiny/proposal_audit.py $D
python -B -X utf8 tools/erp_tiny/report.py $D
python -B -X utf8 tools/erp_tiny/runtime.py $D
python -B -X utf8 tools/erp_tiny/series.py $D
python -B -X utf8 tools/erp_tiny/mild.py $D
python -B -X utf8 tools/erp_tiny/impact.py $D
python -B -X utf8 tools/erp_tiny/curve.py $D
python -B -X utf8 tools/erp_tiny/factorial.py $D
python -B -X utf8 tools/erp_tiny/support.py $D
python -B -X utf8 tools/erp_tiny/paired.py $D n90 d_cap3 c_all
python -B -X utf8 tools/erp_tiny/domains.py $D n90 a_s15 d_cap3 c_all
python -B -X utf8 tools/erp_tiny/reliability.py $D n90 a_s15 d_cap3 c_all
~~~

运行 `series.py` 后，可用 `python -B -X utf8 tools/erp_tiny/plots.py $D` 绘制[三种子效应图](../../../../work_dirs/erp_tiny_20261221_1020/repeat_effects.png)。在至少一组完整训练结果通过 `curve.py` 复核后，加 `--curves` 同时绘制训练曲线。绘图需要 Matplotlib 和中文字体，PNG 与 SVG 均保存在实验目录。

当目录已有 `n90`、`s15`、`s20`、`s30`、`lat_focus`、`lat_cut`、`flat2` 及冻结共现表时，可独立重放细节策略与跨尺度投票。先生成预测再用相同的审计命令复算。位置诊断另需已完成的 `e_cap3` 等预测。相同目录的已存在结果会核查源码与输入哈希，修改逻辑后请使用新的 `--prefix`。

~~~powershell
python -B -X utf8 tools/erp_tiny/detail_replay.py $D
python -B -X utf8 tools/erp_tiny/consensus_replay.py $D
python -B -X utf8 tools/erp_tiny/stability_replay.py $D
python -B -X utf8 tools/erp_tiny/scene_replay.py $D
python -B -X utf8 tools/erp_tiny/location_replay.py $D e_cap3 n90 e_ctx h_tiles t_dense_recover
python -B -X utf8 tools/erp_tiny/audit.py $D
python -B -X utf8 tools/erp_tiny/report.py $D
python -B -X utf8 tools/erp_tiny/runtime.py $D
~~~

`stability_replay.py` 先复现 `v_vote` 的完整预测 SHA256，然后重排同一候选集。端到端 `e_scene` 与 `e_vote` 均完成后，还可以运行 `python -B -X utf8 tools/erp_tiny/angular_replay.py $D` 回放方向关系消融，之后按上面的流程复算。

在 `e_align_odds`、`e_scene`、`e_vote` 和 `u_overlap` 的输出都可用时，运行 `python -B -X utf8 tools/erp_tiny/box_scale_replay.py $D` 可比较按目标分配尺度与固定平均权重。`impact.py` 需要已经复算的逐目标数据与提案统计。`mild.py` 在串联的原生和弱映射验证至少完成一对后可运行，完整的两种训练方式 × 两种输入映射 × 三个微调种子可用 `--complete` 检查。

### 补充小目标监督和 Base 分数校准

[方法说明](DESIGN.md) 中列出了跨倍率新框的接纳条件和已知类分数拟合的训练目标。前两条命令只展开配置。其余命令用于对应组已归档后的复核。`teacher_selection.py` 依赖 122 检测环境，在 122 项目根目录以单线程 CPU 运行。训练集导出的表与验证结果分开保留。

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/micro.json --only t_micro_focus
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/base_views.json --only base_probe base_views
python -B -X utf8 tools/erp_tiny/micro_audit.py $D --probe
python -B -X utf8 tools/erp_tiny/micro_audit.py $D
python -B -X utf8 tools/erp_tiny/teacher_selection.py $D --teacher micro
python -B -X utf8 tools/erp_tiny/fit_quality.py $D
python -B -X utf8 tools/erp_tiny/quality_replay.py $D --bundle orig
python -B -X utf8 tools/erp_tiny/quality_replay.py $D --bundle focus
python -B -X utf8 tools/erp_tiny/quality_replay.py $D --bundle dense
~~~

回放从同一学生的四个尺度缓存中取出实际推理需要的尺度。`orig` 需要 `n90`、`s15`、`s20`、`s30` 和 `e_vote`。`focus` 与 `dense` 使用相应 `_check`、`_vote` 和三个 `g_s` 或 `h_s` 尺度结果。`--checking` 可在生成分数表之前验证投票一致性。新增回放完成后重新运行 `audit.py`、`report.py`、`support.py` 和 `paired.py`。

分数校准的独立推理配置在 [quality.json](quality.json)。此文件是配方，`fit_quality.py` 在实验根目录导出的同名文件是系数表。生成新队列时传入 `--quality-table <原实验根目录>/quality.json`，由 `prepare.py` 验证输入并复制到新目录。同步到 122 的对应实验根目录后，`combo_multi_quality_repeat` 等变体可端到端推理，输出记录系数哈希。

[组合比较脚本](../../../../tools/erp_tiny/factorial.py) 在 `runtime.py` 和 `audit.py` 之后执行。表中只比较验证过的 90k 末步。原生单图的速度和显存从独立加载的推理组读取，排除训练进程本身。`systems.csv` 为系统实测值，`effects.csv` 为训练、推理和两者交互的分项差值。`effects.json` 中的 `arms` 给出逐项系数。交互计算为新权重从原生切到多尺度的变化减去对照权重进行同样切换的变化，`net_forwards` 也按同样系数计算。

### 比较平面图与全景图，检查二阶段训练

先令 `$D` 指向实验目录。以下命令仅做本地统计与配置展开。平面标注用于说明数据分布，不参与训练、打分或筛选验证实例。

~~~powershell
python -B -X utf8 tools/erp_tiny/dataset_contrast.py $D --planar E:/Data/lvis+coco/coco/annotations/instances_val2017.json
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/return_full.json --only r_keep_vote r_whole_vote r_frames_vote
~~~

[后续微调](return_full.json) 在同一个加密加裁剪 90k 末步上额外训练 4,000 步。`r_keep` 照旧，`r_whole` 关闭裁剪，`r_frames` 再恢复有监督的整图。三组均先看原生结果，再对齐三尺度投票、双尺度校准、场景策略和重叠证据重排。它们独立重启学习率，不恢复先前的优化器。已完成对照时可以在 `runtime.py` 后运行 `python -B -X utf8 tools/erp_tiny/warm_effects.py $D`。`warm_systems.csv` 与 `warm_effects.csv` 使用 3407 号种子，`next_` 表示从加密加裁剪的 90k 末步开始，`starting_point` 比较同一微调方式、不同起点。`series.py` 的三种子对照仅收录原版末步微调。

### 追加完整训练与跨种子对照

- [增补小框教师的 90k 配方](long_micro.json) 保持 `f_dense_focus` 的图像管线、初始化和日程不变，仅替换训练伪框文件。比较 `f_micro_focus` 和 `f_dense_focus` 的原生末步、独立加载及相同推理策略。[原教师加裁剪](long_focus.json) 是预留对照，可独立展开。配方存在不代表已运行。
- [固定原生加三倍](fixed3.json) 为每幅图各做两次整图前向，比较同处理下的不同训练点，去掉根据原始尺寸选倍率的影响。也与只做三倍的组分别比较。固定前向次数不代表相同像素数。
- [跨种子推理](repeat_views.json) 使用原版固定权重作为微调起点。对照、加密、加密并恢复训练图三种训练，每种有三个微调种子，分别测原生、三尺度投票与场景选择。[配对程序](../../../../tools/erp_tiny/view_series.py) 核对每个推理点的上游权重、训练步数、策略和种子。先求同种子差值再取均值。`scene_minus_vote` 是切到场景选择后两种训练方法的差值变化。只有部分种子完成时省略 `--complete` 即可得到已验证的组合。`view_effects.csv` 的 `seeds` 是有效配对数。[固定倍率补充对照](fixed3_seeds.json)处理三种训练、三个种子的原生加三倍推理。追加 `--fixed3` 选项会同时比较现有三种推理与固定倍率。
- [小框蒸馏](small_bags.json) 的 32 步预检只核对损失、替换计数及锚框总数，不进入结果排名。训练比较 `t_dense`、`t_bag_tight`、`t_bag_shift` 和 `t_bag_context`，推理对齐 `i_d_vote` 及相应三组 `i_bag_*`。只有微调时启用，验证模型结构沿用学生。

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/long_micro.json --only f_micro_focus_vote
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/fixed3.json --only e_fixed3 f_dense_focus_fixed3
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/small_bags.json --only warm_bag t_bag_tight t_bag_shift t_bag_context
python -B -X utf8 tools/erp_tiny/view_series.py $D --complete
~~~

### 三尺度对照与定位回放

[微调推理配置](warm_views.json) 为 `t_control`、`t_dense` 和 `t_dense_recover` 各提供双尺度校准、三尺度和场景选择。若从全新实验目录重跑，准备程序会把依赖的训练和教师任务一并列出。

以下程序在项目根目录运行。`fit_boxes.py` 只读取和分数校准相同的训练缓存。`box_replay.py` 支持 `--checking`，在生成坐标模型前即可核对原始 107,325 个框。三组回放各自需要与分数校准相同的四档验证输出及实测三尺度结果。回放结束后复算指标，再执行依赖这些结果的分析。

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/warm_views.json --only i_c_vote i_d_vote i_r_vote
python -B -X utf8 tools/erp_tiny/fit_boxes.py $D
python -B -X utf8 tools/erp_tiny/box_replay.py $D --bundle orig
python -B -X utf8 tools/erp_tiny/box_replay.py $D --bundle dense
python -B -X utf8 tools/erp_tiny/box_export.py $D box_orig_flat box_dense_flat box_focus_flat
python -B -X utf8 tools/erp_tiny/fusion.py $D a_s30 n90 s30 support
python -B -X utf8 tools/erp_tiny/fusion.py $D pair_g30 f_dense_focus_check g_s30 support
python -B -X utf8 tools/erp_tiny/fusion.py $D pair_h30 f_dense_check h_s30 support
python -B -X utf8 tools/erp_tiny/joint_replay.py $D --bundle orig
python -B -X utf8 tools/erp_tiny/joint_replay.py $D --bundle focus
python -B -X utf8 tools/erp_tiny/joint_replay.py $D --bundle dense
python -B -X utf8 tools/erp_tiny/box_replay.py $D --bundle focus
python -B -X utf8 tools/erp_tiny/scale_swap.py $D
python -B -X utf8 tools/erp_tiny/score_export.py $D u_binary u_overlap
python -B -X utf8 tools/erp_tiny/audit.py $D
python -B -X utf8 tools/erp_tiny/report.py $D
python -B -X utf8 tools/erp_tiny/support.py $D
python -B -X utf8 tools/erp_tiny/runtime.py $D
python -B -X utf8 tools/erp_tiny/route_test.py $D
python -B -X utf8 tools/erp_tiny/operating.py $D f_dense_focus_vote e_vote f_dense_vote f_dense_scene f_dense_focus_scene
~~~

`box_export.py` 将坐标修正回放的角坐标按单精度序列化，保留原有框次序、类别和分数，导出 `_fp32` 目录。`score_export.py` 保留原始双精度回放并额外写入 `_fp32` 版本。线上分数使用单精度，两个非常接近的分数可能并列。`runtime.py` 同时给出原始偏差和导出后偏差。`route_test.py` 检查具有双尺度、三尺度和场景选择完整缓存的组合。`operating.py` 的首项作为配对对照，每次按参数中的全部组重写 `operating.csv`。`operating_effects.csv` 将已执行 `paired.py` 的方法对和首个参照纳入同一场景重采样，在相同误报预算处先相减再计算区间。阈值在每次抽样后重新确定。

### 固定预算的细节带和校准器复验

[全宽细节带配方](horizon.json) 可展开 4 种权重及对照。`band30` 和 `band45` 均取中间 4/9 图高，`thin30` 和 `thin60` 均取中间 1/4。`upper45` 和 `lower45` 将中心改到图高的 1/4 和 3/4，`full45` 保留全图，计算量更大。[校准配方](calibrated.json) 的 `fix` 在原生加固定三倍上修正坐标，`pos`、`rank` 和 `joint` 依次为三尺度投票后调整坐标、分数、两者都调。`sphere` 为固定三倍下增加纬度特征。配方列出可用选项，实际执行以 `jobs.csv` 为准。

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/horizon.json --only z_focus_band30 z_focus_band45
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/calibrated.json --only cal_focus_fix cal_focus_joint
python -B -X utf8 tools/erp_tiny/horizon_audit.py $D
~~~

生成有校准器的独立队列时，在 `prepare.py` 的 `--out` 与 `--stop` 参数外，按需添加 `--box-table "$D/box_models.json"` 和 `--quality-table "$D/quality.json"`。两表来自 Base 训练缓存。联合策略两表都需要。完成细节带评估后，运行 `python -B -X utf8 tools/erp_tiny/horizon_replay.py $D` 核对实际裁剪、局部坐标及其与独立原生结果合并后的逐框一致性。每个对应权重需另有 `n90` 或 `<权重组>_check` 的原生预测。加 `--complete` 会检查队列所有细节带结果是否齐全。

`factorial.py` 对训练完整的四格才计算 `density_by_crop`，依次是加密加裁剪、仅裁剪、仅加密、原版，系数依次为 +1、−1、−1、+1。四格均须采用相同推理策略。`density_by_crop_by_inference` 比较该交互项从原生推理到指定策略发生了多少变化。

[跨训练点复验方案](detail_transfer.json)把固定三倍坐标修正与全宽细节带用于仅裁剪和追加 4k 的权重。每个细节带推理都要同时保留该学生的独立原生重载，供 `horizon_replay.py` 使用。

### 整图与中间带的嵌套视图

[可选配置](nested.json) 的 `full`、`band`、`thin` 表示三倍整图、中间 4/9 图高和中间 1/4 图高。`pair` 用原生加三倍并修正坐标。其余方案另加二倍整图。`vote` 只做分数投票，`box` 在投票后修正坐标，`joint` 再校准分数，`visible` 去除实际看不到的观察机会。[公式和消融设计](DESIGN.md)

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/nested.json --only v_focus_thin_pair v_focus_band_joint
python -B -X utf8 tools/erp_tiny/nested_replay.py $D --screen focus
python -B -X utf8 tools/erp_tiny/nested_replay.py $D
~~~

第一条命令只展开所需依赖。写入独立队列时，`pair` 和 `box` 传 `--box-table "$D/box_models.json"`，`joint` 和 `visible` 同时传 `--quality-table "$D/quality.json"`。`vote` 无需校准表。脚本会补齐相应原生重载。配置文件列出的组合包含未选入运行队列的候选项，请用 `--only` 明确要复现的实验。

第二条命令为可选的缓存筛选。`focus` 使用 `f_dense_focus_check`、`g_s20`、`g_s30`、`z_focus_band30`、`z_focus_thin30` 的预测，另支持 `base` 和 `dense`。缓存必须来自同一学生，并有 `box_models.json` 和 `quality.json`。重算结果若与已有预测哈希不同，保留原结果并停止。第三条命令只核对已经执行的在线推理，追加 `--complete` 可检查当前队列中的同类任务是否都完成。

### 输入分辨率与人工降采样

[分辨率选择](source_views.json)分别比较固定中间 4/9、固定中间 1/4、可变带宽与相近计算预算。原图能支持二倍输入时，允许细节分支使用更大倍率。`blur_control` 和 `blur_band` 仅对高分辨率组的细节带先下采样。三倍视野的上下平移对照在 [horizon.json](horizon.json)。实际使用的是由图像本身计算的输入尺寸，不需要提前计算验证集标签或划分。

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/source_views.json --only z_focus_source_band z_focus_blur_control z_focus_blur_band
python -B -X utf8 tools/erp_tiny/horizon_replay.py $D
python -B -X utf8 tools/erp_tiny/strip_stages.py $D
python -B -X utf8 tools/erp_tiny/source_view_replay.py $D --screen
python -B -X utf8 tools/erp_tiny/source_view_replay.py $D
~~~

第一条只展开相应运行。后面几条用本轮已收集的结果做独立复核。`strip_stages.py` 依赖 `horizon_replay.csv` 的带状视图清单，完整三倍参照另需对应的三倍单视图预测。`source_view_replay.py --screen` 仅组合可用的独立分支估计效果。去掉 `--screen` 后对已经执行的分辨率策略逐框复核，需预先完成对应的定倍率对照。添加 `--complete` 则检查当前队列中所有分辨率策略及降采样对照齐全。[对照表](DESIGN.md)

### 只调整小目标伪框的 RoI 损失权重

[独立配方](weighted_rois.json) 依次生成训练集教师、短跑、对照和 4,000 步微调。`w_m_` 使用追加窄窗的教师，`w_d_` 使用四窗教师。分类分支 `cls` 和回归分支 `reg` 可以单独打开。`mix` 是同类别和尺寸组内打乱后的负对照。末尾带 `_fixed3` 的任务对同一末步权重加做一次原生加固定三倍的推理。下面先检查最小配对所需的依赖。

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/weighted_rois.json --only warm_weight w_m_view_fixed3 w_m_mix_fixed3
~~~

训练默认读本目录的 [四窗系数](weight_teacher.json) 和 [窄窗系数](weight_micro.json)。程序核验教师导出及系数文件的 SHA256。只有两份训练教师与本轮完全一致时才可使用原系数。需要复算时，在有对应训练教师导出的独立实验目录上执行下列命令。已有同名表且字节不一致时脚本退出，保留原表。不同数值库下重拟合可能有微小差异，重新拟合的结果应作为单独版本记录。

~~~powershell
python -B -X utf8 tools/erp_tiny/fit_pseudo_weight.py $D --source teacher
python -B -X utf8 tools/erp_tiny/fit_pseudo_weight.py $D --source micro
python -B -X utf8 tools/erp_tiny/verify_runs.py $D
~~~

先看 32 步 `warm_weight` 的 `weight_stats`，确认指定分支出现修订后的正样本、人工框修改数为 0。再比较相同教师、相同裁剪、相同推理的配对结果。训练时保留原始教师分数用于裁剪和候选选取，权重修订发生在二阶段 RoI 正例分配之后。[模型和控制变量](DESIGN.md) · [训练实现](../../../../tools/erp_tiny/weighted_detector.py)

### 把伪框监督和裁剪选框分开控制

[配方](crop_sources.json)包含 6 个微调条件各 3 个种子。每个模型有原生验证，另做固定原生加三倍推理。交叉组先做 32 步短跑。无裁剪的两个对照和已有的微调权重可复用。`w_dense_ref_fixed3` 就是 3407 的加密加裁剪固定三倍，直接读取该组，避免重复推理。

| 配置名 | 模型接收的监督 | 引导裁剪的候选 |
| --- | --- | --- |
| `control` | 原版 | 无裁剪 |
| `dense` | 四窗加密 | 无裁剪 |
| `focus` | 原版 | 原版 |
| `dense_target_only` | 四窗加密 | 原版 |
| `dense_window_only` | 原版 | 四窗加密 |
| `dense_focus` | 四窗加密 | 四窗加密 |

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/crop_sources.json --only warm_cross_t warm_cross_w i_t_fixed3 i_w_fixed3
python -B -X utf8 tools/erp_tiny/view_series.py $D --crops
~~~

[实现](../../../../tools/erp_tiny/crop_sources.py)在训练入口分别核对监督文件和选窗文件的哈希。交叉组 `done.json` 和 `jobs.csv` 记录 `supervision_sha256`、`window_sha256`。选窗候选不参与模型的前向输入。监督框依照实际窗口做几何变换，继续沿用原规则匹配。两个文件都只含训练集图像。可在收齐 36 组评估结果后为第二条命令添加 `--complete`。

### 复验三种子下的推理和区域蒸馏

~~~powershell
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/nested_seeds.json --only i_c_band_joint i_d_band_joint i_r_band_joint
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/bag_seeds.json --only i_bag_tight_3408 i_bag_shift_3408
python -B -X utf8 tools/erp_tiny/view_series.py $D --fixed3
python -B -X utf8 tools/erp_tiny/view_series.py $D --nested
python -B -X utf8 tools/erp_tiny/view_series.py $D --bags
~~~

前两条仅展开配置。写入新实验的 `band_joint` 需提供训练集生成的坐标表和分数表，详见上文的嵌套视图说明。[嵌套视图配方](nested_seeds.json)沿用三个微调种子中各自的原版、加密、加密并补回图像模型，比较相同权重的原生、三尺度、场景、固定三倍与四种补充策略。`--nested` 已包含 `--fixed3` 的列，两种命令写入同名 `view_series.csv` 和 `view_effects.csv`，展示完整结果时最后运行 `--nested`。[小框蒸馏配方](bag_seeds.json)在相同加密监督下只改变蒸馏候选的选取，使用 `--bags` 会另存 `bag_series.csv`、`bag_effects.csv`。每组只对已齐备的同种子记录作差，附加 `--complete` 时拒绝缺项。

### 同图配对与误差定位

[配对规则](DESIGN.md) 固定后，可给 `matched_vocab.py` 指定一个参照和一组待比较的预测。程序只读训练结束后的检测框、提案缓存、独立评估及验证标注。第一个任务作统一参照，另对已有的同原始权重和同训练策略组做匹配分析。以下命令会重写本次配对结果，需在本地项目根目录运行。

~~~powershell
python -B -X utf8 tools/erp_tiny/matched_vocab.py $D n90 s15 s30 f_dense f_dense_focus g_s30 f_dense_focus_scene f_dense_focus_vote r_frames r_frames_scene r_frames_overlap t_control t_dense t_dense_recover t_micro_focus
~~~

使用上述对照和三种子记录后，可用 `python -B -X utf8 tools/erp_tiny/plots.py $D --vocabulary` 重绘[配对差值及区间](../../../../work_dirs/erp_tiny_20261221_1020/matched_vocabulary.png)。

[配对清单](../../../../work_dirs/erp_tiny_20261221_1020/vocabulary_design.json) 保存标注哈希及实例 ID。[绝对差异](../../../../work_dirs/erp_tiny_20261221_1020/vocabulary_gaps.csv) 为同一预测下的新类减已知类。无提案缓存的模型不报告 RPN 覆盖。跨设置的差值另见 [vocabulary_changes.csv](../../../../work_dirs/erp_tiny_20261221_1020/vocabulary_changes.csv)。每次使用同一批同图实例，按数据来源内场景重采样。

### 长程训练与记录完整性

长程训练的检查点每万步保存一次，含优化器与学习率调度器。若程序在 90,000 步前因超时退出，[恢复模块](../../../../tools/erp_tiny/resume90.py) 限制为已归档且退出码为 124 的指定任务。核对原检查点 SHA256 和先前每万步的验证预测后，才能在新目录继续。该路径保留原目录和失败记录，后续推理采用恢复任务的最终权重。更新次数和跳步数仅统计恢复段。恢复后的随机增广序列可能改变，需在结果中注明。正常完整训练无此步骤。

已有 90k 训练运行中时，可在 Windows 项目根目录为当前任务启动一次有时限的前台检查。下面以第一组为例。它与原队列使用同一份 `plan.json`，不占 GPU。正常结束不做任何调整。只在退出码 124、原归档与训练参数核验通过、存在完整验证记录和可读的迭代权重时，才把恢复组插入原任务之后，并将依赖它的推理组指向新组。权重哈希由 122 返回，载入前再次计算。卡号、额度、进程和磁盘仍由原队列检查。超时后若仍有他人进程就等待，不能把失败当作正常接续的凭据。

~~~powershell
python -Bu -X utf8 tools/erp_tiny/time_limit.py erp_tiny_20261221_1020 f_dense_focus
~~~

实际复验时将示例队列名替换为自己的新队列。另外可用的任务名为 `f_dense`、`f_micro_focus` 和 `f_focus`。每次只跟随一项，普通报错不自动重试。

本地已收回的任务可通过 `python -B -X utf8 tools/erp_tiny/verify_runs.py $D` 核对 ZIP、任务设置、退出状态、输入权重哈希、上游训练点和预测文件，输出 catalog.json。加 `--complete` 后存在未完成任务会报错。大权重由执行端读入时核验，校验脚本在本地比对的是哈希记录。

输出的 RUNS.md 提供阅读入口，jobs.csv 保留卡号、耗时、切换间隔和 SHA256，metrics.csv 汇总指标。每组 audit.json 含分组计数和逐类结果，per_gt.npz 记录逐目标匹配。只有完成实测且有复算结果的条目进入验证表。

### 本轮记录的批量复核

本机项目根目录中，`$D` 取 `work_dirs/erp_tiny_20261221_1020`。[复核清单](../../../../work_dirs/erp_tiny_20261221_1020/review.json)记录本轮的比较双方和各分析表采用的模型集合。所有命令都只用 CPU，读取已经收回的结果，不申请显卡。

~~~powershell
python -B -X utf8 tools/erp_tiny/review.py $D --only z_focus_thin30
python -B -X utf8 tools/erp_tiny/review.py $D
python -B -X utf8 tools/erp_tiny/review.py $D --panels slices operating vocabulary
~~~

首条只核验指定任务的归档、配置、预测与对应的场景配对结果，并更新总表。第二条核对已完成的全部记录，补齐缺少的比较。第三条按清单重算场景与分辨率分组、误报上限和同图同尺寸配对。完整队列收齐后可分别给第二、三条加 `--complete`。若更换了运行目录与任务名，应相应更新清单。传入 `--only` 时只使用已有的完成记录，绝不会重跑训练。

### 分辨率选择、双带和完整训练后的短程复验

~~~powershell
$D = "work_dirs/erp_tiny_20261221_1020"
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/budget_views.json --only y_focus_band_joint
python -B -X utf8 tools/erp_tiny/prepare.py --recipe configs/baron/ov_erp/tiny/return_seeds.json --only r_keep_fixed3_3408 r_whole_fixed3_3408 r_frames_fixed3_3408
python -B -X utf8 tools/erp_tiny/source_view_replay.py $D --budget
python -B -X utf8 tools/erp_tiny/source_view_replay.py $D
python -B -X utf8 tools/erp_tiny/budget_trial.py $D
python -B -X utf8 tools/erp_tiny/strip_pair_screen.py $D focus
python -B -X utf8 tools/erp_tiny/view_series.py $D --budget
python -B -X utf8 tools/erp_tiny/view_series.py $D --return-full
~~~

前两条仅列出上游任务和目标任务。需要生成新目录时按上文提供 `--out` 和带时区的 `--stop`。第一条的联合校准还需 `--box-table $D/box_models.json --quality-table $D/quality.json`。实际执行前检查空间、账户额度与 GPU 进程。复用本轮结果可从第三条开始，不会触发训练或 GPU 推理。

- [变前向次数配方](budget_views.json)低分辨率图跑原生、二倍整图和三倍局部区域，大图跑原生与 4.5 倍局部区域。[来源回放](../../../../tools/erp_tiny/source_view_replay.py)加 `--budget` 会枚举已有输入对，输出离线结果。不带该选项时只核对已部署方案的逐图类别、坐标、分数与顺序。`budget_trial.py` 对照固定分支次数下的随机分配，并统计填充后的真实像素数。
- [双局部视图](../../../../tools/erp_tiny/strip_pair_screen.py)直接读取三路现有预测。将 `focus` 换成 `base`、`dense`、`crop` 或 `frames` 可复算其他权重，各组输出独立 CSV 文件。
- `view_series.py --budget` 含 `--nested` 的对照，后运行的版本重写同名汇总。`--return-full` 对应[补回整图的种子复验](return_seeds.json)，独立输出 `return_series.csv` 与 `return_effects.csv`。两者采用不同的 90k 起点。各自收齐后可加 `--complete` 拒绝缺失数据。
- 复核实际选窗的训练集曝光计数时，在能导入项目 MMDetection 依赖的环境中从项目根目录运行 `python -B tools/erp_tiny/crop_exposure.py $D`，只需 CPU。该程序核对旧文件，不覆盖内容不同的结果。

### 已知类上下文与方向先验

~~~powershell
python -B -X utf8 tools/erp_tiny/fit_sector_prior.py $D
python -B -X utf8 tools/erp_tiny/sector_replay.py $D --only v_focus_band_joint
~~~

第一条使用 `teacher/teacher.json` 和 `base_views/base_views.npz` 两项已核对的训练集缓存，生成或逐字节核对 `sector_prior.json`。不同平台的数值优化可能有末位差异。复现已有结果可直接用本轮冻结的表，从第二条开始。[回放清单](sector.json)固定表的 SHA-256 与待检验的推理任务。每个任务包含同一组原始框、整图、方向、循环平移标签和按图打乱五组，对照采用相同的学生权重。删除 `--only` 部分会处理已完成的全部输入，添加 `--complete` 时拒绝缺项。

[方法及边界条件](DESIGN.md) · [检测结果与预测哈希](../../../../work_dirs/erp_tiny_20261221_1020/sector_results.csv) · [按图分配对照](../../../../work_dirs/erp_tiny_20261221_1020/budget_trial.csv)

### 复验小目标优先方案

先读[主结果及各步配对](RESULTS.md)。如果只关心末步推理，固定 90k 加密与裁剪学生或用同一权重继续微调 4k，两个入口分别是 `y_focus_band_joint` 和 `y_frames_band_joint`。它们在原队列已完成 GPU 推理。下面的 `prepare.py` 命令只打印依赖，默认不会创建作业。单独做训练消融时，`--only` 可列出数个目标，公共依赖仅出现一次。

~~~powershell
$C = "configs/baron/ov_erp/tiny"
$D = "work_dirs/erp_tiny_20261221_1020"
python -B -X utf8 tools/erp_tiny/prepare.py --recipe "$C/budget_views.json" --only y_base_band_joint y_dense_band_joint y_crop_band_joint y_focus_band_joint y_frames_band_joint
python -B -X utf8 tools/erp_tiny/prepare.py --recipe "$C/return_budget.json" --only y_keep_band_joint_3409 y_whole_band_joint_3409 y_frames_band_joint_3409
python -B -X utf8 tools/erp_tiny/prepare.py --recipe "$C/return_bags.json" --only yb_tight_band_joint yb_shift_band_joint yb_context_band_joint
python -B -X utf8 tools/erp_tiny/prepare.py --recipe "$C/selection_views.json" --only sel_budget_protected sel_frames_protected
~~~

[分辨率选择](budget_views.json)复验四种训练因素组合及恢复图片。第二行实验配方是[90k 后继续训练的三种对照](return_budget.json)，还可把后缀 `_3409` 改为 `_3408` 或去掉后缀以复验种子 3407。第三行是[相同起点的蒸馏区域消融](return_bags.json)，仅替换一个区域，分别对齐小物体、在同纬度错位和扩展上下文。最后一行[名额保护对照](selection_views.json)额外依赖方向校准表。未切换至新推理实现前，旧队列只能用独立 CPU 复核路径。

在已有输出上执行下列命令。原始预测、窗口和校准表都要在 `$D` 中。所有操作都使用本地 CPU，不会连接服务器或发起训练。

~~~powershell
python -B -X utf8 tools/erp_tiny/view_series.py $D --budget --complete
python -B -X utf8 tools/erp_tiny/admission_replay.py $D --panel main --complete
python -B -X utf8 tools/erp_tiny/admission_replay.py $D --panel transfer --complete
python -B -X utf8 tools/erp_tiny/admission_export.py $D --panel main --jobs v_focus_band_joint v_focus_resfull_pair v_focus_resthin_pair y_focus_band_joint --methods sector_only sector_late protected
python -B -X utf8 tools/erp_tiny/admission_export.py $D --panel transfer --jobs y_frames_band_joint --methods sector_only sector_late protected
python -B -X utf8 tools/erp_tiny/selection_verify.py $D
python -B -X utf8 tools/erp_tiny/student_figure.py $D
~~~

`selection_verify.py` 调用和检测器相同的零起始类别接口，先检查图像形状、各视图框与冻结模型哈希，再与 COCO 类别从 1 开始的独立回放比较。只有在另一个目录实际提交并完成 `sel_*` 后，才对该目录使用 `--live` 核验端到端预测。绘图需要已有的场景配对 JSON。绘图脚本会核对比较方向、每一步的差值和完整路径的总差值。

收齐继续训练任务后，分别用 `view_series.py $D --return-budget --complete`、`admission_series.py $D --complete`、`direction_test.py $D --complete`、`view_series.py $D --return-bags --complete` 检验三种子复验。提前执行时可先去掉 `--complete` 查看已完成部分。方向检验还需要上文的 `y_focus_band_joint` 离线输出。

[延后截断和方向消融](CALIBRATION_RESULTS.md) · [额外教师推理](DUAL_RESULTS.md) · [CLIP 视觉复核和计算预算](VISUAL_RESULTS.md) · [训练消融](REPEAT_RESULTS.md) · [主路径可复算点估计](../../../../work_dirs/erp_tiny_20261221_1020/student_effects.csv)
