import unittest
from types import SimpleNamespace

import numpy as np

from tools.erp_tiny.horizon import LAYOUTS, layout


class PanoramaStrips(unittest.TestCase):
    def test_validation_pixel_totals_are_wide(self):
        from tools.erp_tiny.horizon_audit import total_pixels
        sizes = np.array([(8_000_000,8_192_000)]*1228,dtype=np.int32)
        self.assertEqual(total_pixels(sizes),(9_824_000_000,10_059_776_000))
        with self.assertRaises(ValueError):
            total_pixels([(6,5)])

    def test_budget_and_ratio(self):
        for width, height in ((4096,2048),(1920,1080),(2047,1023),(1024,800),(3000,900)):
            for name in ('combo_band45','combo_thin60'):
                s = layout(width,height,name)
                self.assertEqual(s.roi.width,width)
                self.assertFalse(s.roi.cyclic)
                self.assertAlmostEqual(s.roi.y+s.roi.height/2,height/2,delta=.5)
                self.assertAlmostEqual(s.scale[0],s.scale[1],delta=.004)
                expected = (min(1333/width,800/height)*3)**2*width*height
                self.assertAlmostEqual(s.width*s.height/expected,1.,delta=.003)
                self.assertGreaterEqual(s.padded_pixels, s.width*s.height)
                self.assertEqual(s.padded_pixels%1024, 0)

    def test_control_views_change_only_position(self):
        views = [layout(4096,2048,'combo_'+x+'45') for x in ('upper','band','lower')]
        self.assertEqual(len(set(tuple(s.geometry[1:]) for s in views)),1)
        self.assertEqual([s.roi.y for s in views],[57,569,1081])
        for name in LAYOUTS:
            s = layout(2048,1024,name)
            self.assertEqual(s.roi.x,0)
            self.assertTrue(0<=s.roi.y<=1024-s.roi.height)

    def test_same_scale_height_controls(self):
        for w,h in ((1920,960),(2000,1000),(3840,2048),(1280,720)):
            for keys in (('upper30','band30','lower30'),
                         ('thin_upper30','thin30','thin_lower30')):
                views = [layout(w,h,'combo_'+name) for name in keys]
                self.assertEqual(len({v.padded_pixels for v in views}),1)
                self.assertEqual(len({tuple(v.geometry[1:]) for v in views}),1)
                for v,f in zip(views,(.25,.5,.75)):
                    self.assertAlmostEqual(v.roi.y+v.roi.height/2,h*f,delta=.5)

    def test_edge_suppression_and_global_export(self):
        s = layout(2048,1024,'combo_thin60')
        t = s.roi.y
        det = np.array([[0,.6,0.,5.,12.,20.],[1,.71,2000.,10.,2048.,75.],
                        [0,.9,200.,0.,220.,18.],[1,.8,30.,210.,55.,256.]])
        pred = SimpleNamespace(img_id=77, ori_shape=(s.roi.height,s.roi.width),
                               img_shape=(s.height,s.width), strip_geometry=s.geometry, scale_factor=s.scale)
        out, saved = s.export(pred,det,77)
        self.assertEqual(out.shape,(2,6))
        np.testing.assert_array_equal(out[:,:2],det[:2,:2])
        np.testing.assert_allclose(out[:,2:],det[:2,2:]+[0,t,0,t])
        np.testing.assert_array_equal(saved[:,:3], [[77,0,1],[77,0,2]])
        np.testing.assert_allclose(saved[:,3:], out[:,1:])
        self.assertEqual(s.restore(det[:0]).shape,(0,6))
        pred.img_shape=(1,1)
        with self.assertRaises(ValueError):
            s.export(pred,det,77)

    def test_unpack_requires_valid_ids_and_original_coordinates(self):
        from tools.erp_tiny.horizon_replay import unpack
        shapes = {17:layout(2048,1024,'combo_thin60')}
        boxes = np.array([[17,0,2,.7,20,420,40,440]],dtype=np.float32)
        np.testing.assert_allclose(unpack(boxes,shapes,[1,2])[17],boxes[:,2:])
        for index,value in ((0,18),(1,1),(2,3),(2,1.5),(5,240),(7,800),(3,.002),(6,20)):
            bad = boxes.copy()
            bad[0,index] = value
            with self.assertRaises(ValueError):
                unpack(bad,shapes,[1,2])
        self.assertEqual(unpack(boxes[:0],shapes,[1,2]),{})

    def test_uncut_and_invalid(self):
        full=layout(2048,1024,'combo_full45')
        edge=np.array([[1,.4,0.,0.,2048.,1024.]])
        np.testing.assert_allclose(full.restore(edge),edge)
        with self.assertRaises(ValueError):
            full.restore(edge[:,2:])
        with self.assertRaises(ValueError):
            layout(0,100,'combo_band30')
        with self.assertRaises(KeyError):
            layout(200,100,'invalid')
