_base_ = ['./world_full.py']

model = dict(use_pseudo_rpn=False, protect_background=False)
work_dir = 'work_dirs/erp_transfer/world_labels'
