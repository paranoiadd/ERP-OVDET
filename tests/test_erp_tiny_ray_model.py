import unittest

import numpy as np

from tools.erp_tiny.fit_ray_model import optimize
from tools.erp_tiny.ray_model import basis, correct, mix, perspective, targets
from tools.erp_tiny.router_study import tally
from tools.erp_tiny.scene_style_replay import coefficients


class AngularBias(unittest.TestCase):
    def test_angular_translation_and_scale_equivariance(self):
        det = np.array([[1,.6,110.,86.,135.,106.],[1,.6,520.,100.,572.,147.]])
        truth = np.array([[106.,82.,131.,102.],[521.,98.,575.,148.]])
        y = targets(det,truth,1920,960)
        np.testing.assert_allclose(y[0],[-4.,-4.,0.,0.])
        np.testing.assert_allclose(correct(det,1920,960,y),truth)
        big = det.copy()
        big[:,2:] *= 2.
        np.testing.assert_allclose(targets(big,2.*truth,3840,1920),y)
        np.testing.assert_allclose(correct(big,3840,1920,y),2.*truth)
        np.testing.assert_allclose(basis(big,3840,1920,'sphere'),basis(det,1920,960,'sphere'))

    def test_projection_horizon_mirror_and_fallback(self):
        center = np.array([[800.,480.],[800.,280.],[800.,680.],[800.,12.],[800.,420.]])
        extent = np.tile([250.,126.],(5,1))
        size = np.tile([1920.,960.],(5,1))
        size[-1,1] = 1080.
        x = perspective(center,extent,size)
        np.testing.assert_allclose(x[[0,3,4]],0.,atol=1.e-12)
        np.testing.assert_allclose(x[1],x[2]*[-1.,1.,1.,1.,-1.],atol=1.e-12)
        self.assertGreater(x[1,2],0.)
        self.assertGreater(x[1,4],0.)

    def test_against_sampled_camera_boundary(self):
        phi = .73
        w,h = 1920.,960.
        dx,dy = .21,.16
        corners = []
        for u in np.linspace(-1.,1.,151):
            for a,b in ((u,1.),(u,-1.),(1.,u),(-1.,u)):
                tx,ty = a*np.cos(phi)*np.tan(dx),b*np.tan(dy)
                ray = [tx,np.sin(phi)+ty*np.cos(phi),np.cos(phi)-ty*np.sin(phi)]
                corners.append((np.arctan2(ray[0],ray[2]),np.arcsin(ray[1]/np.linalg.norm(ray))))
        xs,ys = np.array(corners).T
        actual = perspective(np.array([[w*.5,h*(.5-phi/np.pi)]]),
                  np.array([[dx*w/np.pi,dy*2.*h/np.pi]]),np.array([[w,h]]))[0]
        expected = [np.log(np.ptp(xs)/(2.*dx)),np.log(np.ptp(ys)/(2.*dy)),
                    (phi-.5*(ys.max()+ys.min()))*h/np.pi]
        np.testing.assert_allclose(actual[2:],expected,atol=1.e-10)

    def test_tiny_clipping_and_bounds(self):
        det = np.array([[7,.9,5.,8.,9.,12.],[7,.1,100.,100.,200.,200.]])
        out = correct(det,1920,960,np.tile([12.,-55.,0.,0.],(2,1)))
        np.testing.assert_allclose(out,[[6.4,6.6,10.4,10.6],[108,92,208,192]])
        with self.assertRaises(ValueError):
            basis(det,0.,960.,'flat')
        with self.assertRaises(ValueError):
            correct(det,1920,960,np.full((2,4),np.nan))

    def test_robust_fit_and_mixture(self):
        y = np.ones((100,4))
        y[-1] = 200
        coef = optimize(np.ones((100,1)),y,np.ones(len(y)))
        self.assertLess(np.max(np.abs(coef-1.)),.03)
        mix_in = np.array([[.5,.5],[1.,0.]])
        val = mix(np.ones((2,1)),mix_in,[coef,coef*3])
        np.testing.assert_allclose(val,np.vstack((2.*coef,coef)))
        with self.assertRaises(ValueError):
            mix(np.ones((2,1)),mix_in*2,[coef,coef*3])

    def test_image_mixture_and_matched_counts(self):
        bank = {k:np.ones((4,10))*j for j,k in enumerate(('360datasets','OSV','indoor','pandora'))}
        np.testing.assert_allclose(coefficients(np.eye(4),bank)[:,0,0],np.arange(4))
        with self.assertRaises(ValueError):
            coefficients(np.eye(4)*2,bank)
        hist = tally(np.array([True,False,True,False]),np.array([True,True,False,True]))
        self.assertEqual(hist,dict(gt=4,before=2,after=3,gained=2,lost=1,net=1))
