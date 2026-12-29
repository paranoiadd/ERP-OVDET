import unittest

import numpy as np

from tools.erp_tiny.context import Context
from tools.erp_tiny.pair_policy import ADAPTIVE, detector_odds, pick
from tools.erp_tiny.detail_policy import choose_detail, context_odds


class DetailPolicy(unittest.TestCase):
    def test_resolution_endpoints_and_middle(self):
        for middle in ('double','lat_focus','lat_cut','flat2','large'):
            self.assertEqual(choose_detail(1280,720,middle),'native')
            self.assertEqual(choose_detail(3840,2048,middle),'triple')
            self.assertEqual(choose_detail(1920,960,middle),middle)
            self.assertEqual(choose_detail(2560,1280,middle),middle)
        with self.assertRaises(ValueError):
            choose_detail(3840,2048,'invalid')

    def test_mixed_detail_selection(self):
        dimensions = [(1280,720), (2000,1000), (3840,2048)]
        for profile, middle in [('combo_mid2','double'), ('combo_tiles','flat2'),
                                ('combo_ctx','large'), ('combo_odds','large')]:
            self.assertEqual([pick(w,h,ADAPTIVE[profile]) for w,h in dimensions],
                             ['native',middle,'triple'])
        with self.assertRaises(ValueError):
            pick(2000,1000,'bad')

    def test_odds_preserve_order_and_boundaries(self):
        model = Context.estimate(np.array([[0,1,0]]*10+[[0,0,1]]*10,dtype=float),'all',{2})
        coarse = np.array([[1.,1.,0.,0.,10.,10.]])
        detail = np.array([[2.,p,2.,2.,4.,4.] for p in [0., .2, .5, .99, 1.]])
        before = detail.copy()
        calibrated = context_odds(model,coarse,detail)
        shift = np.array([1.,0.,0.,0.,0.,0.])
        np.testing.assert_allclose(detector_odds(model,coarse-shift,detail-shift), calibrated-shift)
        self.assertEqual(detector_odds(model,coarse,detail[:0]).shape,(0,6))
        np.testing.assert_array_equal(detail,before)
        np.testing.assert_allclose(calibrated[[0,-1]],detail[[0,-1]])
        self.assertTrue((np.diff(calibrated[:,1])>0).all())
        self.assertTrue((calibrated[:,1]<=detail[:,1]).all())
        self.assertGreater(calibrated[-2,1],model.apply(coarse,detail)[-2,1])
        np.testing.assert_allclose(context_odds(model,coarse[:0],detail),detail)


if __name__ == '__main__':
    unittest.main()
