import unittest

import numpy as np

from tools.erp_tiny.dataset_contrast import aggregate, records, sides, stats


class DatasetComparison(unittest.TestCase):
    def test_long_side_applies_in_both_orientations(self):
        rows = np.array([[2000.,1000.,0.,0.,100.,50.,1.],
                         [1000.,2000.,0.,0.,50.,100.,2.]])
        w,h = sides(rows)
        np.testing.assert_allclose(w, [66.65,33.35])
        np.testing.assert_allclose(h, [33.35,66.65])

    def test_uses_box_area_and_excludes_crowds(self):
        raw = dict(images=[dict(id=7,width=100,height=100)],
                   categories=[dict(id=2,name='bed')],
                   annotations=[dict(image_id=7,category_id=2,bbox=[10.,10.,40.,40.],area=5),
                                dict(image_id=7,category_id=2,bbox=[0.,0.,3.,3.],iscrowd=1)])
        _,groups = records(raw)
        self.assertEqual(len(groups['bed']),1)
        self.assertEqual(stats(groups['bed'])['raw_box_small_pct'],0.)

    def test_equal_classes_do_not_pool_instances(self):
        tiny = np.array([[2000.,1000.,900.,488.,7.,10.,1.]])
        large = np.array([[2000.,1000.,10.,5.,300.,100.,2.]])
        rows, detail = aggregate('x','both',dict(a=np.repeat(tiny,3,axis=0),b=large),['a','b'],3)
        self.assertEqual(rows[0]['input_lt16_pct'],75.)
        self.assertEqual(rows[1]['input_lt16_pct'],50.)
        self.assertEqual(rows[0]['images_with_boxes'],2)
        self.assertEqual([r['central45_pct'] for r in detail],[100.,0.])

    def test_strict_size_and_aspect(self):
        for box in ((100.,100.),(400.,100.),(100.,400.)):
            r = np.array([[1000.,1000.,0.,0.,*box,1.]])
            self.assertEqual(stats(r)['shape_gate_pct'], 0.)
        r = np.array([[1000.,1000.,0.,0.,101.,100.,1.]])
        self.assertEqual(stats(r)['shape_gate_pct'], 100.)


if __name__ == '__main__':
    unittest.main()
