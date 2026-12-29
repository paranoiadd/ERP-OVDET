_base_ = ['./world_full.py']

model = dict(roi_head=dict(bbox_head=dict(loss_cls=dict(
    type='ErpPartialCrossEntropyLoss',
    novel_ids={{_base_.novel_ids}},
    background_factor=0.1,
))))
work_dir = 'work_dirs/erp_transfer/world_partial'
