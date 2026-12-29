import unittest
import numpy as np

from tools.erp_tiny.direction_test import contrasts, key, query, without_direction
from tools.erp_tiny.sector_prior import SectorPrior
from tools.erp_tiny.student_prior import adjust


class QueryAblation(unittest.TestCase):
    def setUp(self):
        self.prior = SectorPrior('sector',np.array([2]),np.array([1]),
                                 np.array([[.4],[1.4]]),np.array([-.2]))
        self.a = np.array([[1,.7,186,30,194,42],[2,.4,3,30,7,41],[2,.4,103,30,107,41]])
        self.native = self.a[:1]

    def test_only_the_query_moves(self):
        correct = query(self.prior,self.a,self.native,200,100,False)
        other = query(self.prior,self.a,self.native,200,100,True)
        np.testing.assert_array_equal(correct,adjust(self.prior,self.a,self.native,200,100,
                                      zero_based=False).astype(np.float32))
        np.testing.assert_array_equal(correct[[0,2,1],1],other[:,1])
        self.assertGreater(correct[1,1],correct[2,1])
        np.testing.assert_array_equal(correct[:,2:],other[:,2:])
        np.testing.assert_array_equal(correct[0],other[0])
        np.testing.assert_array_equal(query(self.prior,self.a,self.native,200,110,True),
                                      query(self.prior,self.a,self.native,200,110,False))

    def test_removing_direction_keeps_intercept_and_global_cues(self):
        plain = without_direction(self.prior)
        self.assertEqual(plain.weights[0,0],.4)
        self.assertEqual(plain.weights[1,0],0.)
        self.assertEqual(self.prior.weights[1,0],1.4)
        np.testing.assert_array_equal(self.prior.offset,plain.offset)
        x = query(plain,self.a,self.native,200,100,False)
        self.assertEqual(x[1,1],x[2,1])
        np.testing.assert_array_equal(x,query(plain,self.a,self.native,200,100,True))

    def test_control_identities(self):
        self.assertEqual(key('student','none','fixed'),'student')
        self.assertEqual(key('student','sector','protected'),'ad_student_protected')
        tests = dict(contrasts())
        self.assertEqual(len(tests),15)
        self.assertTrue(all(sum(c.values())==0 for c in tests.values()))
