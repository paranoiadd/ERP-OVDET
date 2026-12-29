_base_ = ['./control.py']

# Preserve the number of anchors and the shape of the pre-trained RPN.
model = dict(rpn_head=dict(anchor_generator=dict(scales=[4])))
work_dir = 'work_dirs/erp_transfer/small'
