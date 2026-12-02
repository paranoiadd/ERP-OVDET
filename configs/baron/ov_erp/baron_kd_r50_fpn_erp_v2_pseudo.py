_base_ = ['./baron_kd_r50_fpn_erp_v2_modules.py']

model = dict(roi_head=dict(ovd_cfg=dict(baron_kd=dict(use_pseudo_boxes=True))))
work_dir = 'work_dirs/baron_r50_fpn_erp_v2_pseudo'
