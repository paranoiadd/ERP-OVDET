import unittest

import numpy as np

from tools.erp_tiny.edge_regression import (BASIS, PARAMS, SELF, aligned_iou, apply, correction,
                                            design, features, move)
from tools.erp_tiny.fit_edge_regression import learn, targets


class EdgeRegressionTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([[1,.99,5,5,15,15],[1,.42,5,5,16,15],[2,.1,32,10,60,23]],float)
        self.right = np.array([[1,.8,6,5,15,15],[3,.5,32,10,60,23]],float)
        self.gt = np.array([[1,6.,5.,15.,15.],[2,32.,10.,60.,23.]])

    def test_greedy_truth_match_excludes_duplicates_and_wrong_class(self):
        ix,truth = targets(self.rows,self.gt)
        self.assertListEqual(ix.tolist(),[0,2])
        np.testing.assert_array_equal(truth,self.gt[:,1:])
        with self.assertRaises(ValueError):
            targets(self.rows[::-1],self.gt)

    def test_one_reciprocal_pair_only(self):
        x,d = design(self.rows,self.right,100,50)
        self.assertEqual(x[:,len(SELF)].sum(),1)
        self.assertAlmostEqual(d[0,0,0],.1)
        self.assertTrue((d[1:]==0.).all())
        xx,dd = design(self.rows,self.right[:0],100,50)
        np.testing.assert_array_equal(features(x,d,'self'),features(xx,dd,'self'))
        self.assertGreater(features(x,d,'sphere').shape[1],features(x,d,'paired').shape[1])

    def test_bounded_move_and_fixed_score_ablation(self):
        new = move(self.rows,np.ones((3,4))*9.,100,50)
        self.assertAlmostEqual(new[0,0],5+10*PARAMS['limit'])
        same = apply(self.rows,np.ones((3,4))*.02,np.ones(3),100,50,True,False)
        np.testing.assert_array_equal(same[:,:2],self.rows[:,:2])
        rerank = apply(self.rows,np.ones((3,4)),np.ones(3),100,50,False,True)
        np.testing.assert_array_equal(rerank[:,2:],self.rows[:,2:])
        self.assertTrue((rerank[:,1]>self.rows[:,1]).all())
        np.testing.assert_array_equal(aligned_iou(new,new),np.ones(3))

    def test_exact_input_zero_shift(self):
        rows = self.rows[[0,2]]
        x,d = design(rows,self.right,100,50)
        for method in BASIS:
            params = learn(rows,rows[:,2:],x,d,method)
            shift,ratio = correction(x,d,method,params)
            np.testing.assert_array_equal(shift,np.zeros_like(shift))
            np.testing.assert_allclose(ratio,0.,atol=1e-8)
            self.assertEqual(design(rows[:0],self.right,100,50)[0].shape[0],0)
