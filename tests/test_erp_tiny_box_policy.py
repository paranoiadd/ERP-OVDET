import unittest
import numpy as np

from tools.erp_tiny.box_policy import adjust
from tools.erp_tiny.box_vote import COLUMNS
from tools.erp_tiny.quality import COLUMNS as SCORES, rank, features, vote


class BoxPolicy(unittest.TestCase):
    def setUp(self):
        self.base = np.array([[1., .6, 60., 62., 78., 80.], [4., .1, 0., 5., 14., 19.]])
        self.high = np.array([[1., .5, 63., 63., 81., 81.]])
        self.zeros = np.empty((0, 6))
        self.model = np.zeros((2,len(COLUMNS)))
        self.model[:,0] = .5

    def test_missing_view_does_not_change_weight(self):
        pair = adjust(self.base,(self.base,self.high),('native','triple'),2000,1000,self.model)
        triple = adjust(self.base,(self.base,self.zeros,self.high),('native','double','triple'),
                        2000,1000,self.model)
        np.testing.assert_array_equal(pair,triple)
        np.testing.assert_array_equal(pair[:, :2],self.base[:, :2])
        np.testing.assert_array_equal(pair[1],self.base[1])
        np.testing.assert_allclose(pair[0,2:],[61.5,62.5,79.5,80.5])

    def test_joint_reads_scores_on_the_unmodified_boxes(self):
        raw = self.base,self.zeros,self.high
        names = ('native','double','triple')
        scores = np.zeros(len(SCORES))
        scores[SCORES.index('repeats')] = .5
        det = vote(raw,names,2000,1000)
        moved = adjust(det,raw,names,2000,1000,self.model)
        joint = adjust(det,raw,names,2000,1000,self.model,scores)
        np.testing.assert_array_equal(joint,rank(moved,features(det,raw,names,2000,1000),scores))
        self.assertNotEqual(joint[0,1],det[0,1])
        self.assertNotEqual(joint[0,2],det[0,2])

    def test_wrong_views_fail_closed(self):
        for names in (('native','double'), ('triple','native'), ('native',)):
            with self.assertRaises(ValueError):
                adjust(self.base,(self.base,self.high),names,2000,1000,self.model)
        with self.assertRaises(ValueError):
            adjust(self.base,(self.base,self.high),('native','triple'),2000,1000,
                   self.model,np.zeros(len(SCORES)))


if __name__=='__main__':
    unittest.main()
