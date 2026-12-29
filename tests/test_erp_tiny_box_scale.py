import unittest

import numpy as np
from tools.erp_tiny.box_scale import amount, combine


class ScaleWeights(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1.,.4,10.,10.,25.,25.], [2.,.4,150.,40.,210.,100.]])
        self.y = np.array([[1.,.8,12.,10.,27.,25.], [2.,.8,152.,40.,212.,100.]])
        self.size = (2000,1000)

    def test_tiny_and_resolved_boxes_choose_different_views(self):
        result = combine(self.x,self.y,*self.size,'size')
        np.testing.assert_allclose(result, [self.y[0],self.x[1]])
        self.assertEqual(self.x[0,1],.4)
        self.assertEqual(self.y[1,1],.8)

    def test_constant_mixture(self):
        result = combine(self.x,self.y,*self.size,'equal')
        np.testing.assert_allclose(result,.5*(self.x+self.y))

    def test_high_resolution_uses_the_lower_detail_scale(self):
        # 32 original pixels project to 21.33 at the 2666 x 1333 detail scale.
        z = self.x[:1].copy()
        z[0,4:] = 42.
        self.assertAlmostEqual(amount(z,4000,2000,'size')[0],(32.-32.*2666/4000)/16)

    def test_preserve_primary_if_no_views_or_matches(self):
        np.testing.assert_array_equal(combine(self.x,self.y,1280,720,'size'),self.x)
        np.testing.assert_array_equal(combine(self.x,self.y[:0],*self.size,'size'),self.x)
        np.testing.assert_array_equal(combine(self.x[:0],self.y,*self.size,'size'),self.y[:1])

    def test_reapply_joint_limit(self):
        x = np.array([[i%2,.6,i*15.,0.,i*15.+10.,10.] for i in range(120)])
        y = combine(x[:70],x[70:],*self.size,'size')
        self.assertEqual(y.shape,(100,6))
        self.assertRaises(ValueError,amount,x,*self.size,'invalid')
