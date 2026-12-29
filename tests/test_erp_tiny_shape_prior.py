import unittest
import numpy as np

from tools.erp_tiny.shape_prior import COLUMNS, COMMON, ShapePrior, features
from tools.erp_tiny.fit_shape_prior import fit, logistic, permute


class GeometryCalibration(unittest.TestCase):
    def test_only_full_width_inputs_use_angular_width(self):
        rows = np.array([[1.,.7,0.,45.,10.,55.],[1.,.8,0.,20.,10.,30.]])
        self.assertEqual(features(rows[:0],200,100).shape,(0,len(COLUMNS)))
        a,b = features(rows,200,100),features(rows,200,100,True)
        np.testing.assert_equal(a[0],b[0])
        self.assertAlmostEqual(b[1,6],-.5)
        np.testing.assert_equal(features(rows,201,100),features(rows,201,100,True))
        np.testing.assert_equal(features(rows,200,100),features(rows+[0,0,75,0,75,0],200,100))
        np.testing.assert_equal(a[:,:COMMON],b[:,:COMMON])

    def test_correct_only_novel_even_with_large_logits(self):
        coef = np.zeros((2,len(COLUMNS)))
        coef[:,0] = [-100.,100.]
        prior = ShapePrior('joint',np.array([1,4]),coef)
        rows = np.array([[k,.5,5,30,20,45] for k in (1,2,4)])
        changed = prior.adjust(rows,200,100)
        np.testing.assert_allclose(changed[:,1],[1/3,.5,2/3])
        np.testing.assert_equal(changed[:,[0,2,3,4,5]],rows[:,[0,2,3,4,5]])
        self.assertTrue(np.all(rows[:,1]==.5))
        self.assertEqual(prior.adjust(rows[:0],200,100).shape,(0,6))
        with self.assertRaises(ValueError):
            prior.adjust(rows-[1,0,0,0,0,0],200,100)

    def test_permute_geometry_within_size_class_and_format(self):
        n = 128
        x = np.zeros((n,len(COLUMNS)))
        x[:,0] = 1.
        x[:,2] = np.arange(n)%2
        x[:,5] = np.arange(n)//2%2
        x[:,COMMON:] = np.arange(n)[:,None]
        cats = np.arange(n)//4%2
        revised,count = permute(x,cats)
        self.assertGreater(count,80)
        np.testing.assert_equal(revised[:,:COMMON],x[:,:COMMON])
        order = revised[:,COMMON].astype(int)
        np.testing.assert_equal(cats[order],cats)
        np.testing.assert_equal(x[order],revised)
        self.assertEqual(len(np.unique(order)),n)

    def test_learn_and_remove_common_score_model(self):
        x = np.zeros((80,len(COLUMNS)))
        x[:,0] = 1.
        x[:,6] = np.arange(80)%2
        labels = np.repeat([2,3],40)
        y = (labels==2)==(x[:,6]>0)
        p,q,changed = fit(x,y,labels,[2,3],'aspect')
        self.assertEqual(changed,0)
        self.assertGreater(q[0,6]-p[0,6],0)
        self.assertLess(q[1,6]-p[1,6],0)
        self.assertFalse(np.any(q[:,8:]))
        z = logistic(x,np.zeros(80),tuple(range(COMMON)))
        self.assertTrue(np.isfinite(z).all())
        self.assertLess(z[0],0.)
        with self.assertRaises(ValueError):
            logistic(x,np.full(80,2.),tuple(range(COMMON)))


if __name__=='__main__':
    unittest.main()
