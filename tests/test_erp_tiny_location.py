import unittest

import numpy as np

from tools.erp_tiny.location import Location


class PositionTable(unittest.TestCase):
    def setUp(self):
        self.data=np.array([[c,.5,y,s,1.] for _ in range(100)
                            for c,y,s in [(1,.2,8),(1,.8,64),(2,.8,8),(2,.2,64)]])

    def test_opposite_order_across_scales(self):
        model=Location.estimate(self.data,3)
        boxes=np.array([[1.,.5,12.,96.,20.,104.],[1.,.5,12.,68.,76.,132.],
                        [3.,.5,12.,96.,20.,104.]])
        before=boxes.copy()
        result=model.adjust(boxes,1333,500)
        self.assertGreater(result[0,1],.5)
        self.assertLess(result[1,1],.5)
        self.assertAlmostEqual(result[2,1],.5)
        np.testing.assert_array_equal(boxes,before)
        shift=np.array([1.,0.,0.,0.,0.,0.])
        np.testing.assert_allclose(model.adjust(boxes-shift,1333,500,True),result-shift)
        uniform=Location.estimate(self.data,3,'height')
        np.testing.assert_allclose(uniform.adjust(boxes,1333,500),boxes,atol=1e-6)
        with self.assertRaises(ValueError):
            model.adjust(boxes-shift,1333,500)

    def test_shift_invariance_and_empty(self):
        model=Location.estimate(self.data,2)
        boxes=np.array([[1.,.25,12.,96.,20.,104.],[1.,.25,1212.,96.,1220.,104.]])
        result=model.adjust(boxes,1333,500)
        self.assertAlmostEqual(result[0,1],result[1,1])
        np.testing.assert_array_equal(model.adjust(boxes[:0],1333,500),boxes[:0])
        for c in (0.,1.):
            boxes[:,1]=c
            np.testing.assert_array_equal(model.adjust(boxes,1333,500),boxes)
        for mode in ('horizontal','shuffle'):
            a,b=[Location.estimate(self.data,2,mode) for _ in range(2)]
            np.testing.assert_array_equal(a.log_ratio,b.log_ratio)


if __name__=='__main__':
    unittest.main()
