"""A training dataset with unchanged annotation contents and explicit image admission."""
from mmdet.datasets import CocoDataset
from mmdet.registry import DATASETS

from frames import supported_ids


@DATASETS.register_module()
class ErpSupportedDataset(CocoDataset):
    def __init__(self, support_options, **kwargs):
        self.support_options = support_options
        super().__init__(**kwargs)

    def filter_data(self):
        if self.test_mode or not self.filter_cfg.get('filter_empty_gt', False):
            raise ValueError('use only for the filtered detection split')
        ordinary = super().filter_data()
        extra = supported_ids(self.ann_file, **self.support_options)
        seen = {info['img_id'] for info in ordinary}
        if not extra or extra & seen:
            raise ValueError('expected new teacher-only training frames')
        minimum = self.filter_cfg.get('min_size', 0)
        recovered = [row for row in self.data_list if row['img_id'] in extra
                     and min(row['width'], row['height']) >= minimum]
        if len(recovered) != len(extra) or any(row['instances'] for row in recovered):
            raise ValueError('expected empty manual targets on each recovered frame')
        self.recovered = tuple(row['img_id'] for row in recovered)
        return ordinary + recovered
