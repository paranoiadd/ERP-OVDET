_base_ = ['./control.py']

model = dict(region_clip=dict(_delete_=True, weight=0.5, context=1.35, geometry=False,
                              temperature=0.07, relation_weight=0.25))
work_dir = 'work_dirs/erp_transfer/region_planar'
