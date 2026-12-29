"""Check nonlinear human and teacher coordinates, including flips and empty targets."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('mmdet'), 'requires the ERP detector environment')
class TrainResize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/erp_tiny'))
        import ovdet
        from mmdet.utils import register_all_modules
        register_all_modules()

    @classmethod
    def tearDownClass(cls):
        sys.path.pop(0)

    def test_training_and_deployment_agree(self):
        import torch
        from mmdet.structures.bbox import HorizontalBoxes
        from mmengine.structures import InstanceData
        from latitude_training import ErpLatitudeTrain, mapping_for, project_regions

        class Bank:
            def regions_for_sample(self, meta, reference):
                assert not meta['flip'] and meta['scale_factor']==(1.,1.)
                return InstanceData(bboxes=torch.as_tensor(boxes.copy()),
                                    labels=torch.ones(len(boxes), dtype=torch.long))

        image = np.zeros((960,1920,3), np.uint8)
        for profile in ['lat_native','lat_mild']:
            op = ErpLatitudeTrain(profile, 1., dict(type='Resize',scale=(1333,800),keep_ratio=True))
            for boxes in (np.array([[15.,6.,48.,50.],[100.,400.,200.,577.],
                                    [1850.,840.,1910.,940.]],dtype=np.float32),
                          np.empty((0,4),np.float32)):
                data = op(dict(img=image, ori_shape=image.shape[:2], gt_bboxes=HorizontalBoxes(boxes)))
                gt = data['gt_bboxes']
                mapping = mapping_for(960,1920,profile)
                self.assertEqual(data['img'].shape[:2], mapping.shape)
                recovered, keep = mapping.restore(gt.tensor.numpy())
                np.testing.assert_allclose(recovered, boxes, atol=.001)
                self.assertTrue(keep.all())
                for flip in [False,True]:
                    if flip:
                        gt.flip_(data['img_shape'], direction='horizontal')
                    pred = project_regions(Bank(), dict(data, flip=flip, flip_direction='horizontal'), gt.tensor)
                    torch.testing.assert_close(pred.bboxes,gt.tensor,atol=2e-4,rtol=1e-6)
                    self.assertEqual(len(pred),len(boxes))

    def test_resize_fallback(self):
        from unittest.mock import patch
        from latitude_training import ErpLatitudeTrain
        op = ErpLatitudeTrain('lat_native',.5,dict(type='Resize',scale=(1333,800),keep_ratio=True))
        with patch('numpy.random.rand',return_value=.9):
            result=op(dict(img=np.zeros((960,1920,3),np.uint8),ori_shape=(960,1920)))
        self.assertEqual(result['erp_latitude'],'')
        self.assertEqual(result['img_shape'],(667,1333))


if __name__=='__main__':
    unittest.main()
