import unittest
from types import SimpleNamespace
from math import pi

import numpy as np

from tools.erp_tiny.solid_angle import S, convert_box, strict_ground, transform
from tools.erp_tiny.audit import evaluate
from tools.erp_tiny.fusion import intersection


class ERPArea(unittest.TestCase):
    def test_exact_integral_and_resolution_invariance(self):
        _,area = convert_box([0,0,2000,1000],2000,1000,'angular_sphere')
        self.assertAlmostEqual(area/(S*S),4*pi*(180/pi)**2,places=7)
        box = np.array([18.,91.,72.,33.])
        u,a = convert_box(box,2000,1000,'angular_sphere')
        v,b = convert_box(box*2,4000,2000,'angular_sphere')
        np.testing.assert_allclose(u,v)
        self.assertAlmostEqual(a,b)
        _,c = convert_box([18.,876.,72.,33.],2000,1000,'angular_sphere')
        self.assertAlmostEqual(a,c)
        with self.assertRaises(ValueError):
            convert_box(box,3840,2048,'angular_sphere')
        with self.assertRaises(ValueError):
            convert_box([1950,2,55,10],2000,1000,'angular_sphere')

    def test_latitude_aware_intersection(self):
        # The cap above 60 degrees is 1 - cos(30 degrees) of the hemisphere.
        boxes = []
        for box in ([0,0,100,30],[0,0,100,90]):
            p,_ = convert_box(box,360,180,'angular_sphere')
            p[2:] = np.add(p[:2],p[2:]).tolist()
            boxes.append(p)
        self.assertAlmostEqual(intersection(np.array(boxes[:1]),np.array(boxes[1:]))[0,0],
                               1-np.cos(pi/6))

    def test_angular_size_applies_to_unmatched_detections_too(self):
        im = dict(id=1,width=360,height=180)
        a = dict(id=1,image_id=1,category_id=1,bbox=[5,88,3,3],area=9,iscrowd=0)
        gt = SimpleNamespace(imgs={1:im},anns={1:a},cats={1:dict(id=1,name='sample')})
        rows = [dict(image_id=1,category_id=1,score=.9,bbox=[100,1,6,6]),
                dict(image_id=1,category_id=1,score=.8,bbox=a['bbox'])]
        for mode,expected in [('angular_plane',100.),('angular_area',50.),('angular_sphere',50.)]:
            ref = strict_ground(gt,mode)
            result,_,_ = evaluate(ref,transform(rows,ref,mode))
            self.assertAlmostEqual(result['AP_s'],expected)
