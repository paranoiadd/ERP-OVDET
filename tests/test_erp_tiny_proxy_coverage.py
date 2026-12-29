import unittest

import numpy as np

from tools.erp_tiny.proxy_coverage import covered


class TrainingOverlap(unittest.TestCase):
    def test_alternate_query_is_covered_even_with_lower_iou(self):
        # A single prediction may explain multiple pseudo boxes. This is not one-to-one recall.
        det = np.array([[1,.2,0,0,10,10],[2,.5,0,0,9,10]])
        query = np.array([[1,0,0,9,10],[2,0,0,10,10],[3,0,0,5,10],
                          [1,0,0,3,10],[1,0,0,2,10],[1,0,0,5,10]])
        np.testing.assert_array_equal(covered(det,query),[0,0,1,2,3,0])
        np.testing.assert_array_equal(covered(det[::-1],query),[0,0,1,2,3,0])

    def test_no_detections_keeps_denominator(self):
        det = np.empty((0,6))
        np.testing.assert_array_equal(covered(det,np.array([[1,0,0,10,10]])),[3])
        self.assertEqual(covered(det,np.empty((0,5))).size,0)
        with self.assertRaises(ValueError):
            covered(det,np.empty((0,6)))
