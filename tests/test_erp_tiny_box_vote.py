"""Verify geometry-only calibration and the Base-only reciprocal training targets."""
import unittest

import numpy as np

from tools.erp_tiny.box_vote import COLUMNS, ENDS, apply, correction, displacement, support
from tools.erp_tiny.fit_boxes import fit, matched


class TestBoxVotes(unittest.TestCase):
    def setUp(self):
        self.views = ('native', 'double', 'triple')
        self.det = np.array([[2., .72, 30., 60., 46., 76.]])
        self.b = np.array([[2., .6, 33., 59., 49., 75.]])
        self.empty = np.empty((0, 6))
        self.coef = np.zeros((2, len(COLUMNS)))
        self.coef[:, 0] = 1.

    def terms(self, first=None, second=None, third=None, w=2000, h=1000):
        det = self.det if first is None else first
        raw = det, self.b if second is None else second, self.empty if third is None else third
        return support(det, raw, self.views, w, h)

    def test_original_vote_at_zero_and_alternative_at_one(self):
        terms = self.terms()
        np.testing.assert_array_equal(self.det, apply(self.det, terms, self.coef*0., 2000, 1000))
        for factor in (1., 8.):
            out = apply(self.det, terms, self.coef*factor, 2000, 1000)
            np.testing.assert_allclose(out[:, 2:], self.b[:, 2:])
            np.testing.assert_array_equal(out[:, :2], self.det[:, :2])
        blended = apply(self.det, terms, None, 2000, 1000)
        ratio = .6*4./(.72+.6*4.)
        np.testing.assert_allclose(blended[:, 2:], self.det[:, 2:]*(1.-ratio)+self.b[:, 2:]*ratio)

    def test_empty_unmatched_large_and_different_labels(self):
        alt = self.b.copy()
        alt[:, 0] = 3
        large = self.det.copy()
        large[:, 4:] += 120
        for det, alt in ((self.empty,self.empty), (self.det,self.empty), (self.det,alt),
                         (large, large+np.array([0,0,5,0,5,0]))):
            out = apply(det, self.terms(first=det, second=alt), self.coef, 2000, 1000)
            np.testing.assert_array_equal(det, out)

    def test_spherical_features_only_for_horizontal_full_erp(self):
        features, *_ = self.terms()
        self.assertGreater(features[0, 1, 0, -2], 0.)
        self.assertEqual(features[0, 1, 1, -2], 0.)
        self.assertTrue(np.all(self.terms(w=1999)[0][..., -2:] == 0.))

    def test_crowd_cannot_use_same_second_box(self):
        scene = np.vstack([self.det, self.det+np.array([0.,-.1,6.,0.,6.,0.])])
        t = self.terms(first=scene)
        self.assertEqual(int((t[2]>0).sum()), 1)
        truth = [[2., 31., 60., 47., 76.], [3., 30., 60., 46., 76.]]
        i, target = matched(scene, truth, t)
        self.assertEqual(i.tolist(), [0])
        np.testing.assert_allclose(target[0], [[1./16., 0.], [0., 0.]])

    def test_size_head_and_center_head_are_distinct(self):
        alt = self.b.copy()
        alt[:, 2:] = [29., 60., 49., 76.]
        terms = self.terms(second=alt)
        same_center = self.coef.copy()
        same_center[0] = 0.
        out = apply(self.det, terms, same_center, 2000, 1000)
        np.testing.assert_allclose(out[0, 2:], [28., 60., 48., 76.])
        np.testing.assert_allclose(displacement(self.det[:, 2:], out[:, 2:])[0, 1], [np.log(1.25), 0.])

    def test_equal_and_opposite_observations_cancel(self):
        reverse = 2*self.det - self.b
        reverse[:, 1] = self.b[:, 1]
        terms = self.terms(third=reverse)
        np.testing.assert_allclose(correction(terms, self.coef), 0.)

    def test_flat_training_is_blind_to_latitude(self):
        terms = [np.repeat(a, 80, axis=0) for a in self.terms()]
        target = np.repeat(displacement(self.det[:, 2:], self.b[:, 2:]), 80, axis=0)
        model = fit(terms, target, np.ones(80, int), ENDS['flat'])
        self.assertTrue((model[:, ENDS['flat']:] == 0.).all())
        self.assertLess(np.mean((correction(terms,model)-target)**2), np.mean((target*.5)**2))

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            support(self.b, (self.det, self.empty, self.empty), self.views, 2000, 1000)
        with self.assertRaises(ValueError):
            correction(self.terms(), self.coef[:, :3])
        with self.assertRaises(ValueError):
            displacement(np.array([1., 1., 0., 2.]), self.det[0, 2:])


if __name__ == '__main__':
    unittest.main()
