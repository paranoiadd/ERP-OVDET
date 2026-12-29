import unittest

import numpy as np

from tools.erp_tiny.patch_budget import ORDERS, choose, subset


class PatchBudget(unittest.TestCase):
    def test_quota_is_per_image_and_selection_is_reproducible(self):
        image = np.array([42,42,42,42,91])
        labels = np.array([1,1,1,3,1])
        confidence = np.array([.5,.49,.48,.08,.04])
        short = np.array([70.,70.,12.,19.,17.])
        for policy in ORDERS:
            keep = choose(image,labels,confidence,short,2,policy)
            self.assertEqual(int(keep[:4].sum()),2)
            self.assertTrue(keep[-1])
            np.testing.assert_array_equal(keep,choose(image,labels,confidence,short,2,policy))
            self.assertFalse(choose(image,labels,confidence,short,0,policy).any())
        self.assertEqual(set(np.flatnonzero(choose(image,labels,confidence,short,2,'diverse'))),{2,3,4})
        self.assertEqual(set(np.flatnonzero(choose(image,labels,confidence,short,2,'score'))),{0,1,4})

    def test_unobserved_results_do_not_leak(self):
        det = [dict(image_id=1,category_id=i,bbox=[1,1,30,25],score=.4) for i in (1,2,3)]
        verified = [dict(d,score=.6) for d in det]
        out = subset(det,verified,np.array([0,2]),np.array([False,True]))
        self.assertEqual([d['score'] for d in out],[.4,.4,.6])
        self.assertEqual(det[2]['score'],.4)
        verified[2]['category_id'] = 1
        with self.assertRaises(ValueError):
            subset(det,verified,np.array([2]),np.array([True]))
