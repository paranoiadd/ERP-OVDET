import unittest

import numpy as np

from tools.erp_tiny.scale_confidence import evaluate, odds_gap
from tools.erp_tiny.scale_guard import guard, guarded_scale
from tools.erp_tiny.teacher_confidence import variants
from tools.erp_tiny.teacher_resolution import combine


class TestMatchedScoring(unittest.TestCase):
    def setUp(self):
        self.head = np.array([[5,.8,12.,20.,18.,27.],[5,.28,30.,40.,38.,48.],
                              [5,.015,60.,65.,66.,72.],[25,.61,80.,95.,92.,110.]])
        self.alt = np.array([[5,.1,12.,21.,18.,28.],[5,.9,31.,40.,39.,48.],
                             [5,.91,112.,127.,118.,135.]])
        self.shape = (1333,800)

    def test_scale_pool_has_identical_geometry(self):
        outputs,report = evaluate(self.head,self.alt,*self.shape,4)
        self.assertEqual(report['retained'],2)
        self.assertEqual(report['swaps'],1)
        for a in outputs.values():
            np.testing.assert_array_equal(a[:,2:],outputs['original'][:,2:])
            np.testing.assert_array_equal(a[:,0],outputs['original'][:,0])
            self.assertEqual(a[2,1],.455)
            np.testing.assert_array_equal(a[3],self.head[3])
        self.assertEqual(outputs['upward'][0,1],.8)
        self.assertLess(outputs['mutual'][0,1],.8)
        self.assertGreater(outputs['mutual'][1,1],.28)
        np.testing.assert_array_equal(outputs['neutral'][:2,1],self.head[:2,1])
        np.testing.assert_allclose(odds_gap([0.,1.,.5],[1.,0.,.5]),np.log([4.,.25,1.]))

    def test_no_boxes_and_no_matching_class(self):
        extra = self.alt.copy()
        extra[:,0] = 10
        for boxes in (extra,np.empty((0,6))):
            outputs,stats = evaluate(self.head,boxes,*self.shape)
            self.assertEqual(stats['confirmed'],0)
            for arr in outputs.values():
                np.testing.assert_array_equal(arr,outputs['original'])

    def test_preservation_is_exact_even_for_high_confidence_overlap(self):
        out,stats = guarded_scale(self.head,self.alt,*self.shape)
        self.assertEqual(stats['swaps'],1)
        np.testing.assert_array_equal(out[out[:,1]>=.5],self.head[self.head[:,1]>=.5])
        self.assertGreater(out[1,1],self.head[1,1])
        self.assertGreater(out[1,2],self.head[1,2])
        self.assertTrue((out[1:3,1]<.5).all())
        self.assertNotEqual(out[2,2],self.head[2,2])
        near = self.head.copy()
        near[:,1] = [.5,.5-1.e-10,.4999,.5+1.e-10]
        near_alt = near.copy()
        near_alt[:,1] = 1.
        result,_ = guarded_scale(near,near_alt,*self.shape)
        self.assertTrue((result[1:3,1]<.5).all())
        np.testing.assert_array_equal(result[[0,3]],near[[0,3]])
        with self.assertRaises(ValueError):
            guard(self.head,self.head,self.head,self.alt,'protected')

    def test_fixed_teacher_slot_and_recovered_student(self):
        h = self.head.copy()
        h[:,1] = [.12,.05,.001,.02]
        flags = np.array([True,False,False,False])
        raw = np.array([.6,.65,.1,.21])
        controls,stats = variants(h,self.alt,flags,raw,*self.shape)
        verified,_ = combine(h,self.alt,flags,raw,*self.shape,'agree')
        self.assertEqual(stats['replaced'],1)
        self.assertEqual(stats['strong'],1)
        self.assertEqual(stats['weak'],1)
        for arr in controls.values():
            np.testing.assert_array_equal(arr[[0,2]],verified[[0,2]])
            np.testing.assert_array_equal(arr[:,2:],verified[:,2:])
        self.assertEqual(controls['confident'][1,1],verified[1,1])
        self.assertEqual(controls['confident'][3,1],h[3,1])
        self.assertEqual(controls['opposite'][3,1],verified[3,1])
        self.assertEqual(controls['opposite'][1,1],h[1,1])
        self.assertLess(h[1,1],controls['soft'][1,1])
        self.assertLess(controls['soft'][1,1],verified[1,1])


if __name__=='__main__':
    unittest.main()
