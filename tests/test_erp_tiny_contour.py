import unittest

import numpy as np

from tools.erp_tiny import contour as c
from tools.erp_tiny.contour_replay import correction, update


class TestContour(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80,160,3),np.uint8)
        self.image[16:56,48:88] = (64,128,255)
        self.boxes = np.array([[48.,16.,88.,56.]])

    def test_sign_and_forward_axis(self):
        for delta in (0,3,-2):
            q = self.boxes+delta*c.SIGNS
            v = c.describe(self.image,q)
            self.assertEqual(v.shape,(1,4,c.DIM))
            gradient = v[0,:,c.DIMS:].reshape(4,-1,c.CHANNELS)[:,:,0]
            peak = np.argmax(gradient,axis=1)
            self.assertTrue((gradient.max(1)>.2).all())
            self.assertTrue((peak==c.RADIUS-round(delta*40./(40.-2.*delta))).all(),peak)
            np.testing.assert_allclose(c.modify(q,c.target(q,self.boxes),160,80),self.boxes)

    def test_wrap_and_vertical_clamp(self):
        a = self.image.copy()
        a[:,-12:] = 103
        a[-12:] = 174
        q = np.array([[0.,0.,40.,40.]])
        self.assertEqual(int(c.patches(a,q)[0,12,0,0]),103)
        self.assertEqual(int(c.patches(a[:,:158],q)[0,12,0,0]),0)
        self.assertEqual(int(c.patches(a,q)[0,0,14,0]),0)
        self.assertEqual(c.context(q,158,80)[0,0,-1],0)
        self.assertEqual(c.context(q,160,80)[0,0,-1],1)

    def test_clip_bound_and_invalid(self):
        q = np.array([[0.,0.,40.,40.],[2.,5.,42.,45.]])
        self.assertTrue(np.allclose(c.modify(q,np.ones_like(q),160,80),q+c.SIGNS*7.2))
        actual = c.modify(q,-np.ones_like(q),np.array([41,80]),np.array([42,60]))
        np.testing.assert_allclose(actual,[[0.,0.,41.,42.],[0.,0.,49.2,52.2]])
        for bad in (np.full_like(q,np.nan),q[:,:3]):
            with self.assertRaises(ValueError):
                c.modify(q,bad,160,80)
        with self.assertRaises(ValueError):
            c.modify(q,q,160,80,1.05)
        with self.assertRaises(ValueError):
            c.describe(self.image,q[:,::-1])
        self.assertEqual(c.describe(self.image,q[:0]).shape,(0,4,c.DIM))

    def test_determinism_and_score_invariance(self):
        q = np.array([[0.,0.,32.,32.],[2.,5.,42.,45.]])
        a,b = [c.perturb(q,160,80,np.random.default_rng(3407)) for _ in range(2)]
        np.testing.assert_array_equal(a,b)
        steps = {'context':q*0.,'contour':np.ones_like(q)*.05}
        rows = [dict(score=.7,category_id=k,image_id=30,bbox=box)
                for k,box in enumerate(([0.,0.,32.,32.],[9.,9.,18.,15.],[2.,5.,40.,40.]))]
        out = update(rows,[0,2],q,np.array([[160,80],[160,80]]),correction(q,steps,'small'))
        self.assertEqual(rows[1:],out[1:])
        self.assertEqual(out[0]['score'],.7)
        np.testing.assert_allclose(out[0]['bbox'],[1.6,1.6,28.8,28.8])
        self.assertEqual(rows[0]['bbox'],[0.,0.,32.,32.])
        for key,factor in [('context',0),('none',0),('half',.5),('reverse',-1),('full',1)]:
            np.testing.assert_allclose(correction(q,steps,key),factor*steps['contour'])

    def test_mlp_export(self):
        model = dict(inputs=1,center=[1.],std=[2.],layers=[([[2.]],[-1.]),([[3.]],[1.])])
        x = np.zeros((1,4,c.DIM),np.float32)
        x[0,:,0] = [-50.,3.,7.,100.]
        np.testing.assert_allclose(c.predict(x,model),[[.1,.4,1.6,3.4]],atol=1.e-6)
