_base_ = ['./control.py']

# Inference only. The crop teacher uses the frozen CLIP stored in the checkpoint.
model = dict(
    roi_head=dict(ovd_cfg=dict(baron_kd=dict(use_pseudo_boxes=False))),
    clip_fusion=dict(_delete_=True, topk=64, context=1.35, geometry=True, clip_weight=0.75,
                     logit_scale=80.0, nms_iou=0.6),
)
work_dir = 'work_dirs/erp_transfer/clip_eval'
