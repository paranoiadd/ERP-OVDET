# 全景检测框的尺度补充与跨模型校正

这是后处理工具。从已经生成的检测结果开始，输出原图坐标下的 COCO bbox JSON。运行时只用原始 BGR 全景图、图像索引、未校正预测和包内的冻结参数。单张预测不需要标注、来源标签、网络连接或 GPU。安装 NumPy 与 OpenCV 后，在解压目录用以下命令校验文件和合成输入。请保留 tools 下的目录结构。

~~~bash
python -B tools/erp_tiny/resolution_check.py
~~~

## 单学生路径

~~~bash
python -B tools/erp_tiny/resolution_infer.py --tables . --images images.json --image-root images --protected protected.json --extra extra.json --output student.json
~~~

- `images.json` 是包含 `id`、`width`、`height`、`file_name` 的图片列表，或带 `images` 字段的 COCO 字典。图片相对路径以 `--image-root` 为根。使用原始图像方向，不应用 EXIF 旋转。
- 每份预测均为列表，元素含 `image_id`、`category_id`、`score`、`bbox`。类别按 `classes.json` 的 1 到 71 编号，框为原图像素 `[x,y,width,height]`。每次运行选用未存在的输出文件。
- `--protected` 为保留已知类输出、限制新类名额后的学生预测，每图至多 100 框。必须处于几何校正之前。只传这一项时执行球面边界校正，按六个图像带的外观估计校正参数混合权重。可用 `--gate joint` 同时纳入已知类响应。
- `--extra` 应只含同一学生、同一权重、同一图片的互补尺度新类预测，已经过方向先验调整，尚未几何校正。不能重复使用整图检测。验证方案对长边像素密度较高的图补充 2 和 3 倍，其余图补充 4.5 倍。具体切换由项目的 `horizon.high_resolution` 决定。该输入由项目根目录的 `python -B tools/erp_tiny/resolution_export.py work_dirs/erp_tiny_20261221_1020 --only rb_tight student rb_context` 从原始窗口缓存生成。包本身不含原始窗口、方向先验或检测器。
- `--scale identity` 关闭互补尺度，`repeat_iou` 和 `repeat` 只给对应框重打分，`replace` 只用新候选替换低分框，`joint` 同时重排与补框，默认 `boxes` 还更新匹配框位置。`permuted` 用于打乱一致性对照。互补输入单独按 `bands` 校正。复现实验时四尺度使用默认 `--gate bands`。

## 推理时再加入教师

~~~bash
python -B tools/erp_tiny/resolution_infer.py --tables . --images images.json --image-root images --protected protected.json --mixed mixed.json --student raw_student.json --teacher raw_teacher.json --output combined.json
~~~

`--mixed` 是学生和教师融合并可选用 CLIP 重排后的结果。`--student` 和 `--teacher` 是融合前的两份检测。必须同时指定这三项。每个混合新类框必须能按图像、类别、校正前坐标在两个来源中唯一定位。坐标容差为 10⁻⁷ 像素，请保留导出精度。若混合前先平均坐标，不能用此入口推断来源。双模型可同时传 `--extra`。

`--policy identity` 只校正融合框的几何位置。`tiny` 为教师分辨率不足的候选恢复学生置信度，`swap` 仅重新开放学生名额，`joint` 结合二者，`boxes` 继续调整有对应关系的框，默认 `agree` 还允许学生给教师框提供分数支持。`all`、`opposite` 是尺寸门控的消融。已知类条目和总输出数保持与 `--mixed` 相同。

## 流式调用

~~~python
from tools.erp_tiny.resolution_infer import ResolutionPredictor

post = ResolutionPredictor('.', gate='bands', scale='boxes', policy='agree')
single = post.image(bgr, protected, extra=extra)
dual = post.image(bgr, protected, mixed=mixed, student=student, teacher=teacher)
~~~

各参数都只放同一幅图的数据。没有检测时传空列表，不使用某支路时省略该参数。输入图像是原始分辨率的 uint8 BGR 数组。处理前后保留槽位顺序，若下游按分数截断，请在输出后排序。校正模型仅针对本项目 v2 类别表和坐标定义核实过，移植到其他数据时需另做验证。

## 补充消融

- 双模型下 `--policy agree --recovery confident` 只允许原始学生分数至少 0.5 的保留框恢复置信度。`--recovery anchor` 禁用对保留学生框的分数恢复，`soft` 按原始分数连续加权，`opposite` 只允许较低分数。默认 `standard` 保留所有小框的原策略。这些开关固定教师分数支持、替换槽位、几何位置和输出数。选择其他 `--policy` 时必须保持 `--recovery standard`。
- 传入 `--extra` 后，可用 `--scale protected` 保留原始高分槽位，对初始分数低于 0.5 的原有框线性衰减坐标和打分的改变量。`positions` 只衰减坐标移动，`inverted` 为反向控制。`neutral`、`mutual`、`upward`、`shuffled` 在保留四尺度位置与新增候选的前提下，依次测试不重复加分、相互取信、仅向上修正和随机错配。每条路径只运行同一学生一次所需的视图。
- 流式调用使用相同参数名，如 `ResolutionPredictor('.', recovery='confident')`。`--recovery` 只影响双模型，`--scale` 只影响传入互补预测的路径。
