_base_ = ['./control.py']

model = dict(
    roi_head=dict(ovd_cfg=dict(baron_kd=dict(use_pseudo_boxes=False))),
    world_fusion=dict(
        prediction_file='{{fileDirname}}/../../../../work_dirs/erp_eval_cache/world_v2_predictions.json',
        min_iou=0.5, single_view_weight=0.9,
    ),
)
work_dir = 'work_dirs/erp_transfer/world_eval'
