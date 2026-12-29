_base_ = ['./world_partial.py']

model = dict(rpn_head=dict(anchor_generator=dict(scales=[4])))
work_dir = 'work_dirs/erp_transfer/world_partial_small'
