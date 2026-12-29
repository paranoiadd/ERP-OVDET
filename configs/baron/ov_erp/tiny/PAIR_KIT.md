# 从学生与教师的预测直接复现双模型结果

这个包包含方向先验、教师多视图融合、全景几何校正、候选替换和分数恢复。只需 NumPy、OpenCV、原始全景图片和以下几份检测输出。运行时不读取 GT 或数据来源标签。压缩包不含检测器权重、预测和图片。请在解压目录运行。

~~~bash
python -B tools/erp_tiny/pair_check.py
python -B tools/erp_tiny/pair_infer.py --tables . --images images.json --image-root images --native native.json --student student.json --protected protected.json --world world.json --output paired.json
~~~

## 输入

模型必须共享项目中的 71 类词表和 ID。`classes.json` 列出了 Base 和 Novel 类。每种学生输出都应由同一权重生成，且尚未做边界校正或 CLIP 重排。

| 参数 | 内容 | v2 外扩上下文，3407 的输入 |
|---|---|---|
| `--images` | 原始图像索引，字段为 `id`、`file_name`、`width`、`height` | `panorama_images.json` |
| `--image-root` | 上述相对路径的共同根目录 | `data/four_datasets_merge/releases/v1/images/val` |
| `--native` | 学生原生单次前向，提供已知类空间先验 | `rb_context_check/predictions.bbox.json` |
| `--student` | 按分辨率分配视图的学生 | `yb_context_band_joint/predictions.bbox.json` |
| `--protected` | 保留学生已知类名额、重新选择新类的学生 | `ad_yb_context_band_joint_protected/predictions.bbox.json` |
| `--world` | 推理时的 YOLO-World 三视图输出，含检测框和各自视图来源 | `work_dirs/erp_eval_cache/world_v2_predictions.json` |
| `--output` | 尚未存在的输出文件，保存融合后的全部框 | 自行指定 |

三个学生文件均为结果列表。每个框包含 `image_id`、`category_id`、`score` 和原图像素 `bbox=[x,y,width,height]`。`world.json` 使用项目 `tools/cache_erp_world_eval.py` 的推理缓存格式。顶层包含 `info` 和 `predictions`，后一项用图片相对文件名索引，值含 `shape=[height,width]`、`image_sha256` 和 `detections`。每个教师框还应包含非空且不重复的 `views` 列表，取值为 `erp`、`left`、`right`。必须保留定位和分数精度。程序核对词表顺序、图像字节摘要、图片尺寸、教师输入大小 1280 和阈值 0.1。双模型的 Base 输出来自融合，与单学生 Base 有区别。

## 开关

默认 `--recovery confident` 只对融合前原始分数至少 0.5 的保留学生小框恢复部分置信度。`--recovery anchor` 关闭这项恢复，对较宽松的误报预算有参考价值。`--recovery standard` 允许所有尺寸符合条件的保留学生小框恢复。`--gate bands` 使用全景外观估计几何校正参数，`--gate joint` 额外使用已知类响应。只有默认外观路径在三种子分支上做了系统验证。

程序在同一幅图上先用教师原生及裁剪视图的一致性和学生证据融合检测，再通过校正后的受保护学生补框。需要逐步消融、传入已有融合结果或只用学生时，见同包 `RESOLUTION_KIT.md`。流式接口示例使用 H × W × 3 的 uint8 BGR 原图，所有列表只包含同一张图片的数据。

~~~python
from tools.erp_tiny.pair_infer import DetectorPair

model = DetectorPair('.', recovery='confident')
result = model.image(bgr, image_id, native=native, student=student,
                     protected=protected, detections=teacher_view_rows)
~~~
