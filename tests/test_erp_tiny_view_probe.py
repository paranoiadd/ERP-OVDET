import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

from tools.erp_tiny.prepare import DEFAULT, select
from tools.erp_tiny.proposals import ViewStageCache
from tools.erp_tiny.view_coverage import partition
from tools.erp_tiny.view_stage_report import unpack


class Rpn:
    def predict(self,x,samples,rescale=False):
        self.last = [NS(bboxes=np.array([[1.,2.,5.,6.]]),scores=np.array([.8]))]
        return self.last


class BoxHead:
    def _predict_after_normalize_cls_score(self,roi,scores,bbox_pred,img_meta,rescale=False,rcnn_test_cfg=None):
        boxes = roi[:,1:].copy()
        if rescale:
            boxes /= 2
        if rcnn_test_cfg is None:
            return NS(bboxes=boxes,scores=scores)
        n = rcnn_test_cfg.max_per_img
        result = NS(bboxes=boxes[:n],scores=scores[:n,4],labels=np.full(len(boxes[:n]),4))
        if n==100:
            self.original = result
        return result


class TestViewProbe(unittest.TestCase):
    def test_capture_all_stages_preserves_original_result(self):
        rpn,bbox = Rpn(),BoxHead()
        model = NS(rpn_head=rpn,roi_head=NS(bbox_head=bbox))
        cfg = NS(max_per_img=100)
        strip = [35,50,400,100]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with ViewStageCache(model,path) as cache:
                for local in (False,True):
                    meta = dict(img_id=13,scale_factor=(2.,2.),ori_shape=(50,200),img_shape=(100,400))
                    if local:
                        meta['strip_geometry'] = strip
                    a = rpn.predict(None,[NS(metainfo=meta)],rescale=False)
                    self.assertIs(a,rpn.last)
                    scores = np.zeros((120,72))
                    scores[:,4] = np.linspace(.9,.12,len(scores))
                    scores[:,-1] = .99
                    roi = np.tile([0.,1.,2.,5.,6.],(120,1))
                    out = bbox._predict_after_normalize_cls_score(roi,scores,None,meta,
                                                                 rescale=local,rcnn_test_cfg=cfg)
                    self.assertIs(out,bbox.original)
                    self.assertEqual(cfg.max_per_img,100)
            self.assertNotIn('predict',vars(rpn))
            self.assertNotIn('_predict_after_normalize_cls_score',vars(bbox))
            info = cache.finish({13:[strip]})
            self.assertEqual(info['view_stages'],2)
            with np.load(path/'view_stages.npz',allow_pickle=False) as items:
                first,second = list(unpack(items))
            self.assertEqual(second[1]['decoded'][0,0],5)
            self.assertEqual(len(second[1]['wide']),120)
            self.assertEqual(len(second[1]['kept']),100)
            np.testing.assert_allclose(first[1]['rpn'][0,2:],[.5,1.,2.5,3.])
            for stage in ViewStageCache.stages:
                np.testing.assert_allclose(second[1][stage][0,2:],[.5,36.,2.5,38.])

    def test_restore_on_failure(self):
        model = NS(rpn_head=Rpn(),roi_head=NS(bbox_head=BoxHead()))
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError),ViewStageCache(model,Path(tmp)):
                model.rpn_head.predict(None,[],rescale=False)
            self.assertNotIn('predict',vars(model.rpn_head))
            self.assertNotIn('_predict_after_normalize_cls_score',vars(model.roi_head.bbox_head))
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_recipe_and_partition(self):
        recipe = json.loads((DEFAULT.parent/'view_probe.json').read_bytes())
        items = select(recipe)
        self.assertEqual(len(items),6)
        self.assertNotIn('save',items[-2])
        self.assertEqual(items[-1]['save'],'view_stages')
        self.assertEqual(items[-1]['profile'],items[-2]['profile'])
        primary = np.array([[.6,.5],[.6,.25],[.7,.2],[0.,0.],[0.,0.],[.11,.03],[.1,0.]])
        additional = np.zeros_like(primary)
        additional[3:6] = primary[:3]
        found = partition(np.ones(7,bool),primary,additional)
        np.testing.assert_array_equal(np.array(list(found.values())),np.eye(7,dtype=bool))


if __name__=='__main__':
    unittest.main()
