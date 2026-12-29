import unittest

import numpy as np

from tools.erp_tiny.fit_visual_quality import fit, metrics, visual_channels
from tools.erp_tiny.visual_quality import CONTROL, EXTRA, appearance, correction, features, revise


class IncrementalQuality(unittest.TestCase):
    @staticmethod
    def sample():
        rng = np.random.default_rng(100)
        n = 256
        c = rng.integers(1,4,n)
        score = rng.uniform(.02,.8,n)
        y = rng.integers(0,2,n)
        v = rng.standard_normal((n,512))
        v[np.arange(n),c-1] += y*4.
        v /= np.linalg.norm(v,axis=1)[:,None]
        boxes = np.column_stack((np.zeros((n,2)),rng.uniform(5.,300.,(n,2))))
        x = features(c,score,boxes,np.full(n,2048),np.full(n,1024),v,np.eye(71,512))
        return x,v,y,c

    def test_control_has_no_access_to_crop_features(self):
        x,v,y,c = self.sample()
        self.assertEqual(x.shape[1],len(CONTROL+EXTRA))
        m = fit(x,v,y,c,False)
        self.assertEqual(m['control'][len(CONTROL):],[0.]*len(EXTRA))
        self.assertNotIn('channels',m)
        report = metrics(x,v,y,c,m)
        self.assertLess(report['full']['log_loss'],report['control']['log_loss']-.15)

    def test_evidence_and_centered_feature_arms_are_additive(self):
        x,v,y,c = self.sample()
        m = fit(x,v,y,c,True)
        a = correction(x,v,c,m,'text')
        b = correction(x,v,c,m,'channels')
        np.testing.assert_allclose(correction(x,v,c,m,'joint'),a+b)
        for k in np.unique(c):
            self.assertAlmostEqual(float(b[c==k].mean()),0.,places=9)
        # Constant features cannot shift the category prior.
        fixed = np.ones_like(v)
        same = visual_channels(fixed,c,y,np.zeros(len(y)))
        np.testing.assert_allclose(appearance(c,fixed,same),0.,atol=1.e-10)

    def test_update_limits_and_identity(self):
        original = np.array([0.,1.,.5,.5,.27])
        delta = np.array([20.,-20.,-10.,10.,0.])
        np.testing.assert_allclose(revise(original,delta),[0.,1.,1/3,2/3,.27])
        with self.assertRaises(ValueError):
            revise(original,np.full(5,np.nan))
