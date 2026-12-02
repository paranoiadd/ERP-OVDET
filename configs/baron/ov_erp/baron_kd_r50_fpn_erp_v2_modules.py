_base_ = ['./baron_kd_r50_fpn_erp_v2_baseline.py']

custom_imports = dict(
    imports=['ovdet.methods.baron.erp_pseudo_kd'], allow_failed_imports=False)

model = dict(roi_head=dict(ovd_cfg=dict(baron_kd=dict(
    type='ErpBaronKD',
    use_pseudo_boxes=False,
    pseudo_box_file='{{fileDirname}}/../../../data/metadata/erp_v2_train_pseudo_146.json',
    pseudo_score_thr=0.0,
    teacher_reprojection=False,
))))

work_dir = 'work_dirs/baron_r50_fpn_erp_v2_modules_off'
