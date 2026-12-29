import unittest
import numpy as np
from tools.erp_tiny.completion import (N_BINS, accumulate, candidates, fit, opportunities,
                                       replace, targets)


class LabelCompletion(unittest.TestCase):
    def setUp(self):
        self.novel = (2,3)
        self.det = np.array([[1,.7,5,5,12,12],[2,.01,45,10,52,18]])
        self.pool = np.empty((0,6))
        self.obs = opportunities(self.det,self.pool,self.novel,2000,1000)
        self.pseudo = np.array([[3,5,5,12,12]])
        self.y = targets(self.det,self.pool,self.pseudo,self.novel,self.obs)
        exposure,hits = np.zeros((2,71,2,N_BINS),int)
        accumulate(exposure,hits,self.obs,self.y)
        self.model = fit(100*exposure,35*hits)

    def test_already_covered_pseudo_boxes_and_overlapping_proposals_are_excluded(self):
        self.assertEqual(self.y.sum(),1)
        self.assertTrue(self.y[0,1])
        self.assertFalse(self.obs.eligible[1,0])
        pool = np.array([[3,.1,5,5,12,12]])
        obs = opportunities(self.det,pool,self.novel,2000,1000)
        self.assertFalse(obs.eligible[0,1])
        self.assertFalse(targets(self.det,pool,self.pseudo,self.novel,obs).any())

    def test_matching_budget_and_preserving_known_outputs(self):
        out,info = replace(self.det,self.obs,self.model,self.novel,'joint')
        shuffled,neg = replace(self.det,self.obs,self.model,self.novel,'shuffle')
        self.assertEqual((info['donor'],info['label']),(0,3))
        self.assertEqual(info['dropped'],neg['dropped'])
        np.testing.assert_array_equal(self.det[0],out[0])
        np.testing.assert_array_equal(self.det[0,2:],out[1,2:])
        np.testing.assert_array_equal(out[:,1],shuffled[:,1])
        self.assertFalse(np.any(self.model.donor_shuffle==np.arange(71)))
        self.assertEqual(candidates(self.obs,self.model,'joint')[1,0],-1.)

    def test_high_scores_are_untouched_unless_exchange_is_forced(self):
        det = self.det.copy()
        det[1,1] = .99
        obs = opportunities(det,self.pool,self.novel,2000,1000)
        for mode in ('transition','joint','shuffle'):
            same,info = replace(det,obs,self.model,self.novel,mode)
            np.testing.assert_array_equal(det,same)
            self.assertIsNone(info)
        for mode in ('forced','forced_shuffle'):
            self.assertIsNotNone(replace(det,obs,self.model,self.novel,mode)[1])

    def test_no_alternatives_or_no_slots(self):
        for det in (self.det[:1],self.pool):
            obs = opportunities(det,self.pool,self.novel,2000,1000)
            self.assertIsNone(replace(det,obs,self.model,self.novel,'forced')[1])
