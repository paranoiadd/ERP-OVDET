_base_ = ['./world_consensus_small.py']

model = dict(train_cfg=dict(rcnn=dict(sampler=dict(teacher_reg_side=32))))
work_dir = 'work_dirs/erp_transfer/world_reliable_small'
