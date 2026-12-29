_base_ = ['./boxes.py']

# The external teacher was queried with the target vocabulary. This is a
# separate supervision setting even when its labels are omitted from the loss.
model = dict(
    world_file='{{fileDirname}}/../../../../data/metadata/erp_v2_world_train.json',
    selection=dict(single_min=0.35, multi_min=0.18, ignore_min=0.15),
)
work_dir = 'work_dirs/erp_transfer/world_boxes'
