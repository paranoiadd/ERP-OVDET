"""Exercise the actual BARON proposal selection before training-only seed replacement."""
import importlib.util
from pathlib import Path
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec('mmdet'), 'requires the ERP detector environment')
class SmallBags(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/erp_tiny'))
        import ovdet
        from mmdet.utils import register_all_modules
        register_all_modules()

    @classmethod
    def tearDownClass(cls):
        sys.path.pop(0)

    @staticmethod
    def regions():
        import torch
        from mmengine.structures import InstanceData
        return InstanceData(bboxes=torch.tensor([[0.,20.,16.,36.],[32.,20.,70.,60.],
                                                 [44.,8.,50.,15.],[70.,30.,82.,43.]]),
                            scores=torch.tensor([.7,.96,.91,.76]),
                            support=torch.tensor([2.,2.,2.,1.]),
                            labels=torch.tensor([4,4,4,4]))

    def test_only_small_boxes_and_same_latitude_control(self):
        from small_bags import pick
        boxes = self.regions()
        self.assertEqual(pick(boxes, (80,120), 'tight').tolist(), [[0.,20.,16.,36.]])
        self.assertEqual(pick(boxes, (80,120), 'context').tolist(), [[0.,12.,24.,44.]])
        self.assertEqual(pick(boxes, (80,120), 'shift').tolist(), [[32.,20.,48.,36.]])
        self.assertEqual(pick(boxes[-1:], (80,120), 'shift').tolist(), [[46.,30.,58.,43.]])
        self.assertEqual(len(pick(boxes[1:3], (80,120), 'tight')),0)
        self.assertEqual(len(pick(boxes[:0], (80,120), 'tight')),0)

    def test_preserve_best_seed_and_no_in_place_change(self):
        import torch
        from small_bags import replace_one
        boxes = self.regions()
        anchor = torch.tensor([[1.,2.,8.,12.]])
        old = boxes.bboxes.clone()
        picked, changed = replace_one(boxes, anchor)
        self.assertTrue(changed)
        self.assertTrue(torch.equal(boxes.bboxes,old))
        self.assertTrue(torch.equal(picked.bboxes[0],anchor[0]))
        self.assertTrue(torch.equal(picked.bboxes[1:],old[1:]))
        self.assertEqual(len(picked),len(boxes))
        self.assertFalse(replace_one(boxes[:1],anchor)[1])
        self.assertFalse(replace_one(boxes,anchor[:0])[1])
        boxes.scores[:] = 1.
        self.assertTrue(torch.equal(replace_one(boxes,anchor)[0].bboxes[0],old[0]))

    def test_actual_kd_path_passes_anchor_through_metadata(self):
        import torch
        from mmdet.structures import DetDataSample
        from mmengine.config import Config
        from mmengine.structures import InstanceData
        from small_bags import ErpSmallBagKD
        cfg = Config.fromfile('configs/baron/ov_erp/transfer/world_full.py')
        settings = dict(cfg.model.roi_head.ovd_cfg.baron_kd)
        settings.pop('type')
        settings.update(boxes_cache=None, use_pseudo_boxes=False)
        kd = ErpSmallBagKD(anchor_mode='tight', **settings)
        regions = self.regions()
        class Bank:
            @staticmethod
            def regions_for_sample(meta, gt):
                return regions
        kd.anchor_bank = Bank()
        kd.anchor_selection = cfg.model.selection
        kd.anchor_categories = torch.ones(71,dtype=torch.bool)
        sample = DetDataSample(metainfo=dict(img_shape=(80,120), img_id=34))
        sample.gt_instances = InstanceData(bboxes=torch.tensor([[2.,53.,45.,78.]]))
        rpn = InstanceData(bboxes=torch.tensor([[65.,52.,105.,75.]]),scores=torch.tensor([.96]))
        sampled = []
        original = kd.neighborhood_sampling.sample
        def observe(box, shape):
            sampled.append(box)
            return original(box, shape)
        kd.neighborhood_sampling.sample = observe
        kd.sample(rpn,sample)
        self.assertEqual(sampled,[[2.,53.,45.,78.],[0.,20.,16.,36.]])
        self.assertEqual(kd.counts,dict(images=1,eligible=1,replaced=1,seeds=2,seeds_after=2))
        self.assertEqual(rpn.bboxes.tolist(),[[65.,52.,105.,75.]])

    def test_only_uncached_full_kd_pipeline(self):
        from mmengine.config import Config
        from small_bags import configure
        cfg = Config.fromfile('configs/baron/ov_erp/transfer/world_full.py')
        cfg.model.type = 'ErpTinyDetector'
        with self.assertRaises(ValueError):
            configure(cfg,'tight',20000)
        configure(cfg,'tight',4000)
        self.assertEqual(cfg.model.roi_head.ovd_cfg.baron_kd.type,'ErpSmallBagKD')
        self.assertEqual(cfg.model.type,'ErpSmallBagDetector')


if __name__=='__main__':
    unittest.main()
