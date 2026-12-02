_base_ = ['./baron_kd_r50_fpn_erp_v2_pseudo.py']

model = dict(roi_head=dict(ovd_cfg=dict(baron_kd=dict(teacher_reprojection=True))))
work_dir = 'work_dirs/baron_r50_fpn_erp_v2_pseudo_reprojection'
