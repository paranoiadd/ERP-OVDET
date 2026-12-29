"""Tests exercise the same merge, gate and proposal code as the ERP experiments."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from pycocotools.coco import COCO

from tools.erp_tiny.fusion import by_image, coco_rows, merge, nms
from tools.erp_tiny.audit import evaluate, validate_rows
from tools.erp_tiny.proposal_audit import top_overlap, unpack
from tools.erp_tiny.proposals import ProposalCache


class FusionTests(unittest.TestCase):
    def test_classwise_and_budget(self):
        rows=np.array([[1,.8,10,10,18,18],[2,.7,10,10,18,18],[1,.9,11,11,19,19],
                       [1,.3,500,30,502,32],[3,.01,20,20,22,22],[4,np.nan,20,20,22,22]])
        self.assertEqual([1,2,1],nms(rows)[:,0].tolist())
        np.testing.assert_allclose(nms(rows,2)[:,1],[.9,.7])
        other=np.asarray([[1,.2,i*4,20,i*4+3,25] for i in range(180)])
        self.assertEqual(len(merge(other[:95],other[95:],1333,666,'union')),100)
        np.testing.assert_allclose(by_image(coco_rows(9,other))[9],other)

    def test_gate_does_not_touch_global_scores_or_inputs(self):
        a=np.array([[1,.55,100,100,220,220],[2,.4,10,10,18,18]])
        b=np.array([[1,.88,100,100,220,220],[2,.7,10,10,18,18],[3,.62,500,300,505,309]])
        a0,b0=a.copy(),b.copy()
        joined=merge(a,b,1333,666,'tiny')
        self.assertEqual(joined.shape,(3,6))
        np.testing.assert_allclose(joined[:,1],[.70,.62,.55])
        scores=merge(a,b,1333,666,'support')[:,1]
        self.assertTrue(.7<scores[0]<=1)
        np.testing.assert_array_equal(a,a0)
        np.testing.assert_array_equal(b,b0)

    def test_coco_small_is_area_slice(self):
        gt=COCO()
        gt.dataset=dict(info={},images=[dict(id=1,width=2048,height=1024)],
            categories=[dict(id=1,name='chair'),dict(id=2,name='clock')],
            annotations=[dict(id=1,image_id=1,category_id=1,bbox=[0,0,20,20],area=400,iscrowd=0),
                         dict(id=2,image_id=1,category_id=1,bbox=[110,100,20,160],area=3200,iscrowd=0)])
        gt.createIndex()
        rows=[dict(image_id=1,category_id=1,score=.9,bbox=[0,0,20,20])]
        validate_rows(gt,rows)
        raw=json.dumps(rows,sort_keys=True)
        scores,classes,ev=evaluate(gt,rows)
        self.assertEqual(json.dumps(rows,sort_keys=True),raw)
        self.assertAlmostEqual(scores['AP50_s'],100)
        self.assertAlmostEqual(scores['AR50_s'],100)
        self.assertTrue(49<scores['AP50']<52)
        self.assertEqual(list(classes),['chair'])
        with self.assertRaises(ValueError):
            validate_rows(gt,[dict(rows[0],bbox=[2040,0,12,12])])


class TensorView:
    def __init__(self,values):
        self.values=np.asarray(values,dtype=np.float32)
    def cpu(self):
        return self
    def detach(self):
        return self
    def float(self):
        return self
    def numpy(self):
        return self.values


class ProposalTests(unittest.TestCase):
    def test_actual_callback_rescales_and_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            p=SimpleNamespace(bboxes=TensorView([[20,8,40,32],[50,32,100,60]]),scores=TensorView([.6,.9]))
            item=SimpleNamespace(img_id=918,metainfo=dict(scale_factor=(.5,.4)))
            fn=lambda x,data,rescale=False: [p]
            head=SimpleNamespace(predict=fn)
            pc=ProposalCache(path)
            pc.start(head)
            self.assertIs(head.predict(None,[item],rescale=False)[0],p)
            pc.finish(head)
            self.assertIs(head.predict,fn)
            filename=path/'proposals.npz'
            a=unpack(filename,pc.information()['proposals_sha256'])
            self.assertEqual(set(a),{918})
            np.testing.assert_allclose(a[918],[[100,80,200,150,.9],[40,20,80,80,.6]])
            np.testing.assert_allclose(top_overlap([[40,20,80,80]],a[918],(1,2)),[[0,1]])
            with self.assertRaises(ValueError):
                unpack(filename,'0'*64)

    def test_empty_candidates(self):
        np.testing.assert_array_equal(top_overlap([[0,0,10,10]],np.empty((0,5))),np.zeros((1,3)))


if __name__=='__main__':
    unittest.main()
