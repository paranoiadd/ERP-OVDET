_base_ = ['../ov_coco/baron_kd_faster_rcnn_r50_fpn_syncbn_90kx2.py']

data_root = '{{fileDirname}}/../../../data/four_datasets_merge/releases/v2/'
checkpoint_root = '{{fileDirname}}/../../../checkpoints/'
clip_checkpoint = checkpoint_root + 'clip_vitb32.pth'
text_embeddings = '{{fileDirname}}/../../../data/metadata/erp_v2_clip_attn12.npy'

# Both CocoDataset and CocoMetric decode labels in the v2 category order.
classes = (
    "person", "leopard", "boat", "bird", "car",
    "deer", "elephant", "bus", "bicycle", "traffic sign",
    "ship", "dog", "truck", "hyaenidae", "ball",
    "fish", "skateboard", "plane", "motorcycle", "surfboard",
    "cat", "van", "backpack", "indoor light fixture", "cabinet",
    "window", "potted plant", "clock", "sink", "chair",
    "door", "microwave", "vase", "table", "mirror",
    "tv", "bed", "book", "sofa", "cup",
    "picture", "wine glass", "phone", "keyboard", "computer",
    "heater", "bottle", "oven", "refrigerator", "bowl",
    "toilet", "board", "mouse", "fan", "airconditioner",
    "fireplace", "bathtub", "washer", "crosswalk", "warning_line",
    "bucket", "clothes", "cushion", "extinguisher", "faucet",
    "outlet", "paper extraction", "shoes", "shower head", "towel",
    "streetlight",
)
base_ids = (
    1, 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18,
    19, 20, 22, 24, 26, 30, 31, 32, 34, 38, 42, 43, 44, 45,
    46, 48, 49, 51, 52, 53, 55, 56, 57, 58, 59, 61, 62, 63,
    64, 65, 66, 67, 68, 69, 70, 71,
)
class_weight = [
    1.0 if category_id in base_ids else 0.0
    for category_id in range(1, len(classes) + 1)
] + [0.7]
metainfo = dict(classes=classes)
train_annotations = 'annotations/train_base.json'
train_images = dict(img='../v1/images/train/')
val_images = dict(img='../v1/images/val/')

det_dataset = dict(
    type='CocoDataset',
    data_root=data_root,
    ann_file=train_annotations,
    data_prefix=train_images,
    metainfo=metainfo,
    filter_cfg=dict(filter_empty_gt=True, min_size=32),
    pipeline={{_base_.det_pipeline}},
)
ovd_dataset = dict(
    type='CocoDataset',
    data_root=data_root,
    ann_file=train_annotations,
    data_prefix=train_images,
    metainfo=metainfo,
    filter_cfg=dict(filter_empty_gt=False),
    pipeline={{_base_.ovd_pipeline}},
)
train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    sampler=dict(batch_size=2, source_ratio=[1, 1]),
    dataset=dict(datasets=[det_dataset, ovd_dataset]),
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='annotations/val_full.json',
        data_prefix=val_images,
        metainfo=metainfo,
    ),
)
test_dataloader = val_dataloader
val_evaluator = [
    dict(type='CocoMetric', ann_file=data_root + 'annotations/val_base.json',
         metric='bbox', prefix='Base', format_only=False),
    dict(type='CocoMetric', ann_file=data_root + 'annotations/val_novel.json',
         metric='bbox', prefix='Novel', format_only=False),
]
test_evaluator = val_evaluator

model = dict(
    roi_head=dict(
        clip_cfg=dict(
            image_encoder=dict(init_cfg=dict(checkpoint=clip_checkpoint)),
            text_encoder=dict(init_cfg=dict(checkpoint=clip_checkpoint)),
        ),
        ovd_cfg=dict(
            baron_kd=dict(boxes_cache=dict(json_path=data_root + train_annotations)),
        ),
        bbox_head=dict(
            num_classes=len(classes),
            cls_embeddings_path=text_embeddings,
            loss_cls=dict(class_weight=class_weight),
        ),
    ),
)

load_from = checkpoint_root + 'res50_fpn_soco_star_400.pth'
# Scale the stock 0.04 learning rate from its 64-image batch to two images.
optim_wrapper = dict(optimizer=dict(lr=0.00125))
randomness = dict(seed=3407)
work_dir = 'work_dirs/baron_r50_fpn_erp_v2_baseline'
