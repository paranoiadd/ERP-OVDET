import unittest

import numpy as np

from tools.erp_tiny.patch_budget import choose
from tools.erp_tiny.patch_value import POLICIES, fit, lookup, request, verify


class CropRequests(unittest.TestCase):
    def setUp(self):
        self.images = np.array([3,2,3,1,2,3,2,3,3,3,2,3,2,3,3])
        self.c = np.array([1,1,2,2,2]*3)
        self.p = np.array([.5,.1,.15,.1,.3]*3)
        self.s = np.array([9.,31.,12.,41.,80.]*3)
        self.delta = np.arange(len(self.p))*.06-.4
        self.table = fit(self.c,self.p,self.s,self.delta,self.delta+.4)

    def test_aligned_budget_no_unrequested_pixels(self):
        for mode in POLICIES:
            called = []
            z,mask = verify(self.images,self.c,self.p,self.s,self.table,mode,
                            lambda ix: called.extend(ix) or self.delta[ix])
            np.testing.assert_array_equal(called,np.flatnonzero(mask))
            check = POLICIES[mode]
            self.assertEqual(mask.sum(),sum(min(check.budget,(self.images==i).sum()) for i in (1,2,3)))
            if check.priority!='value':
                np.testing.assert_array_equal(choose(self.images,self.c,self.p,self.s,
                                              check.budget,check.priority),mask)
            if check.correction!='fill':
                np.testing.assert_array_equal(z[~mask],self.p[~mask])
            self.assertTrue(np.all((z>=0)&(z<=1)))

    def test_analytic_moments_and_empty_groups(self):
        one = np.array([1,1,1,1])
        s = np.array([10.,10.,10.,10.])
        p = np.full(4,.1)
        a = np.array([-.2,.2,-.2,.2])
        v = fit(one,p,s,a,a+.5)
        np.testing.assert_allclose(lookup(v,one,p,s),np.tile([0.,.04,.5,1.,.04],(4,1)),atol=1.e-12)
        self.assertTrue(np.isfinite(lookup(v,one,p,s+100)).all())
        negative = fit(one,p,s,a,.5-a)
        self.assertTrue(np.all(lookup(negative,one,p,s)[:,-1]==0))

    def test_reject_mismatched_crop_results(self):
        with self.assertRaises(ValueError):
            verify(self.images,self.c,self.p,self.s,self.table,'fill4',lambda ix:np.zeros(1))
        with self.assertRaises(ValueError):
            request(self.images,self.c+3,self.p,self.s,self.table,POLICIES['tiny4'])
        with self.assertRaises(ValueError):
            fit(self.c,self.p,self.s,self.delta+3,self.delta+.4)
