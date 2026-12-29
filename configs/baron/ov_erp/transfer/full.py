_base_ = ['./region.py']

model = dict(use_pseudo_rpn=True, protect_background=True)
work_dir = 'work_dirs/erp_transfer/full'
