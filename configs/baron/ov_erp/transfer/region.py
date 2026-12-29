_base_ = ['./region_planar.py']

model = dict(region_clip=dict(geometry=True))
work_dir = 'work_dirs/erp_transfer/region'
