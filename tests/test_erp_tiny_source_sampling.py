import unittest
import numpy as np

from tools.erp_tiny.horizon import ROUTES, high_resolution, layout
from tools.erp_tiny.strip_stages import coverage, stages


class SourceSampling(unittest.TestCase):
    def test_dimension_decision_and_geometry(self):
        for w,h in ((1920,960),(2000,1000),(3840,2048),(1280,720),(2666,1400),(2665,1400)):
            high = w >= 2666
            self.assertEqual(high_resolution(w,h), high)
            for profile,(low,large) in ROUTES.items():
                view = layout(w,h,profile)
                control = layout(w,h,large if high else low)
                self.assertEqual(view.roi,control.roi)
                self.assertEqual(view.scale,control.scale)
                self.assertEqual(view.padded_pixels,control.padded_pixels)
                degraded = high and profile.startswith('combo_blur_')
                self.assertEqual(view.reduce_source,degraded)
                self.assertEqual(view.geometry[:4],control.geometry)
                self.assertEqual(view.geometry[4:],list(view.reduced_shape) if degraded else [])

    def test_downsampling_only_changes_high_resolution_source(self):
        for w,h in ((1920,960),(3840,2048)):
            for low,high in (('combo_blur_control','combo_blur_band'),('combo_band30','combo_source_band')):
                a,b = layout(w,h,low),layout(w,h,high)
                self.assertEqual(a.roi,b.roi)
                self.assertEqual(a.reduce_source,b.reduce_source)
                if w==1920:
                    self.assertEqual(a,b)
                else:
                    self.assertAlmostEqual(b.width/a.width,1.5,delta=.001)

    def test_wrong_labels_selection_and_final_hits_do_not_overlap(self):
        boxes = np.array([[1,1,4,4],[5,5,8,8],[10,10,13,13],[20,20,25,25]],float)
        labels = np.array([0,1,2,3])
        pred = np.array([[0,.6,5,5,8,8],[2,.2,10,10,13,13],[3,.9,20,20,24,25]],float)
        any_ok,same,tight = coverage(boxes,labels,pred)
        np.testing.assert_array_equal(any_ok,[False,True,True,True])
        np.testing.assert_array_equal(same,[False,False,True,True])
        np.testing.assert_array_equal(tight,same)
        lost = stages(np.zeros(4,bool),any_ok,same,np.array([False,False,False,True]))
        np.testing.assert_array_equal(np.stack(list(lost.values())),np.eye(4,dtype=bool))
        with self.assertRaises(ValueError):
            stages(np.zeros(4,bool),any_ok,same,np.ones(4,bool))

    def test_a_match_in_one_view_is_not_a_unique_tp(self):
        boxes = np.array([[0,0,10,10],[1,0,11,10]],float)
        labels = np.array([3,3])
        pred = np.array([[3,.9,0,0,10,10]])
        _, same, _ = coverage(boxes,labels,pred)
        self.assertEqual(same.sum(),2)
        empty = np.empty((0,6))
        self.assertTrue(all(not x.any() for x in coverage(boxes,labels,empty)))


if __name__=='__main__':
    unittest.main()
