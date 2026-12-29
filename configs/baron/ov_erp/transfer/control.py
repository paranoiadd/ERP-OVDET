_base_ = ['../baron_kd_r50_fpn_erp_v2_modules.py']

custom_imports = dict(
    imports=[
        'ovdet.models.losses.erp_partial_ce',
        'ovdet.models.roi_heads.baron_bbox_heads.erp_bbox_head',
        'ovdet.models.detectors.erp_transfer',
    ],
    allow_failed_imports=False,
)

# COCO IDs are one-based. The three archived classes stay outside the experiment.
novel_ids = (5, 10, 23, 25, 27, 28, 29, 33, 35, 36, 37, 39, 40, 41, 47, 50, 54, 60)
model = dict(
    type='ErpTransferDetector',
    classes={{_base_.classes}},
    novel_ids=novel_ids,
    use_pseudo_rpn=False,
    protect_background=False,
    use_world_labels=False,
    balance_world=False,
    world_file=None,
    region_clip=None,
    clip_fusion=None,
    selection=dict(single_min=0.96, multi_min=0.85, ignore_min=0.85,
                   limit=16, small_slots=5, min_side=6, base_iou=0.5, nms_iou=0.55),
    roi_head=dict(
        bbox_head=dict(type='ErpRegionBBoxHead'),
        ovd_cfg=dict(baron_kd=dict(
            use_pseudo_boxes=True,
            pseudo_box_file='{{fileDirname}}/../../../../pseudo_words/outputs/erp_v2_train_fresh.json',
        )),
    ),
    train_cfg=dict(rcnn=dict(sampler=dict(type='ErpRegionSampler', protect_iou=0.5))),
)
default_hooks = dict(
    logger=dict(log_metric_by_epoch=False),
    checkpoint=dict(interval=10000, max_keep_ckpts=2, save_last=True,
                    save_best='Novel/bbox_mAP_50', rule='greater'),
)
work_dir = 'work_dirs/erp_transfer/control'
