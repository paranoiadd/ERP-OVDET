import unittest
import numpy as np

from tools.erp_tiny.base_views import schedule, check_views, unpack


class BaseViews(unittest.TestCase):
    def setUp(self):
        self.images = [dict(id=i, width=w, height=w//2) for i, w in enumerate([1000, 1920, 3840])]
        self.sample = dict(order=schedule(self.images),
                           rows=np.asarray([[j+1, .8, 1, 2, 5, 7] for j in range(6)], np.float32),
                           offsets=np.array([0, 1, 2, 2, 3, 4, 5, 6]))

    def test_empty_pass_and_multiple_scales(self):
        a, b, c = unpack(self.images, self.sample)
        self.assertEqual(a[1], ('native',))
        self.assertEqual(b[1], ('native', 'large', 'double'))
        self.assertEqual(c[1], ('native', 'double', 'triple'))
        self.assertEqual(b[2][1].shape, (0, 6))
        self.assertEqual(c[2][-1][0, 0], 6)
        self.assertEqual(c[2][-1].dtype, np.float64)

    def test_reject_wrong_image_or_scale(self):
        for col in range(2):
            order = self.sample['order'].copy()
            order[0, col] += 1
            with self.assertRaises(ValueError):
                check_views(self.images, dict(self.sample, order=order))

    def test_reject_malformed_box_and_nonfinite_score(self):
        for col, value in ((0, 0), (0, 71.5), (1, 1.01), (1, float('nan')), (4, 1)):
            bad = self.sample['rows'].copy()
            bad[0, col] = value
            with self.assertRaises(ValueError):
                check_views(self.images, dict(self.sample, rows=bad))

    def test_reject_wrong_boundaries(self):
        for bad in ([0, 1, 1, 2, 3, 4, 5, 7], [0, 1, 1, 0, 2, 3, 4, 6], [1, 2, 3]):
            with self.assertRaises(ValueError):
                check_views(self.images, dict(self.sample, offsets=np.array(bad)))
