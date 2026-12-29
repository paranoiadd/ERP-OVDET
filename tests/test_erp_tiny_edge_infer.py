import copy
import unittest

from tools.erp_tiny.edge_infer import correct, infer


class EdgeInference(unittest.TestCase):
    def setUp(self):
        self.im = [dict(id=7,width=2000,height=1000)]
        self.first = dict(image_id=7,category_id=2,bbox=[100.,120.,30.,12.],score=.4)
        self.base = dict(self.first,category_id=1)
        self.rows = [self.first,self.base]
        self.w = [[0.]*10 for _ in range(4)]
        self.w[0][3] = .2
        self.w[2][3] = .1
        self.table = {2},{'student':self.w,'teacher':[[-v for v in row] for row in self.w]}

    def test_no_gt_and_only_novel_boxes_change(self):
        original = copy.deepcopy(self.rows)
        out = infer(self.im,self.rows,self.table)
        self.assertEqual(self.rows,original)
        self.assertEqual(out[1],self.base)
        self.assertEqual(out[0]['score'],.4)
        self.assertAlmostEqual(out[0]['bbox'][0],102.4)
        self.assertAlmostEqual(out[0]['bbox'][2],28.8)
        self.assertEqual(out[0]['category_id'],self.first['category_id'])

    def test_use_parent_confidence_but_keep_final_score(self):
        fused = [dict(self.first,score=.7)]
        out = infer(self.im,fused,self.table,sources={'teacher':self.rows})
        self.assertAlmostEqual(out[0]['bbox'][0],97.6)
        self.assertEqual(out[0]['score'],.7)
        for sources in ({'teacher':[]},{'teacher':self.rows,'student':self.rows}):
            with self.assertRaises(ValueError):
                infer(self.im,fused,self.table,sources=sources)

    def test_center_and_span_controls(self):
        box = self.first['bbox']
        center = correct(box,.4,2000,1000,self.w,'center')
        scale = correct(box,.4,2000,1000,self.w,'extent')
        self.assertAlmostEqual(center[2],box[2])
        self.assertAlmostEqual(scale[0]+scale[2]/2,box[0]+box[2]/2)
        self.assertAlmostEqual(center[0],101.8)
        self.assertAlmostEqual(scale[2],28.8)
        with self.assertRaises(ValueError):
            infer(self.im,[self.first]*101,self.table)

    def test_shape_and_boundary_guards(self):
        for bad in ([0.,0.,-1,1],[0.,0.,1,float('nan')]):
            with self.assertRaises(ValueError):
                infer(self.im,[dict(self.first,bbox=bad)],self.table)
        r = infer(self.im,[dict(self.first,bbox=[0.,10.,8.,9.])],self.table,origin='teacher')
        self.assertEqual(r[0]['bbox'][0],0.)
