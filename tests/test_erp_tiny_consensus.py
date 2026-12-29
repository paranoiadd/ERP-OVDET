import unittest
import numpy as np
from tools.erp_tiny.consensus import MODES, branches, pairs, refine


class DetailVotes(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[1.,.6,10,10,30,30],[1.,.3,14,14,34,34],[2.,.7,40,10,48,14]])
        self.b = np.array([[1.,.6,11,11,31,31],[3.,.7,40,10,48,14]])
        self.args = (2000,1000,('large','double'))

    def test_branch_order_and_matching(self):
        self.assertEqual(branches(1280,720),())
        self.assertEqual(branches(2000,1000),('large','double'))
        self.assertEqual(branches(3840,2048),('double','triple'))
        i,j = pairs(self.a,self.b)
        self.assertEqual((i.tolist(),j.tolist()),([0],[0]))
        self.assertEqual(pairs(self.a[:0],self.b)[0].size,0)

    def test_finer_resolution_receives_more_weight(self):
        before=self.a.copy()
        a,b=refine(self.a,self.b,*self.args,'align')
        np.testing.assert_array_equal(self.a,before)
        np.testing.assert_allclose(a[0,2:],b[0,2:])
        self.assertGreater(a[0,2],10.5)
        self.assertLess(a[0,2],11.)
        np.testing.assert_array_equal(a[1:],self.a[1:])
        np.testing.assert_array_equal(a[:,1],self.a[:,1])

    def test_scores_and_scale_aware_penalty(self):
        a,b=refine(self.a,self.b,*self.args,'guard')
        self.assertGreater(a[0,1],self.a[0,1])
        self.assertLess(a[1,1],self.a[1,1])
        self.assertEqual(a[2,1],self.a[2,1])
        self.assertEqual(b[1,1],self.b[1,1])
        for mode in MODES:
            x,y=refine(self.a,self.b[:0],*self.args,mode)
            self.assertEqual(y.shape,(0,6))
            self.assertTrue(np.isfinite(x).all())


if __name__=='__main__':
    unittest.main()
