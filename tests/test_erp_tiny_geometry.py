import unittest
import numpy as np
from tools.erp_tiny.geometry import Window, windows, canonical_short


class TestViews(unittest.TestCase):
    def test_coverage_without_output_wrap(self):
        for w,h in ((1920,960),(2000,1000),(3840,2048),(1280,720)):
            for zoom in (2,3,4):
                for cyclic in (False,True):
                    views=windows(w,h,zoom,cyclic)
                    self.assertEqual(len(views),zoom+1)
                    seen=np.zeros(w,bool)
                    for v in views:
                        self.assertEqual(v.cyclic,cyclic and w==2*h)
                        seen[max(0,v.x):min(w,v.x+v.width)]=True
                    self.assertTrue(seen.all())

    def test_round_trip_and_clipping(self):
        a=windows(2000,1000,2)[0]
        self.assertLess(a.x,0)
        boxes=np.array([[1,450,28,479],[1900,481,1980,492],[1006,400,1200,500]])
        crop,frac=a.project(boxes)
        np.testing.assert_allclose(frac,[1,1,0])
        back,keep=a.restore(crop)
        np.testing.assert_array_equal(keep,[True,False,False])
        b,k=a.restore(crop,allow_context=True)
        np.testing.assert_array_equal(k,[True,True,False])
        np.testing.assert_allclose(b[:2],boxes[:2])
        self.assertFalse(a.restore([[-a.x-10,45,-a.x+20,62]])[1][0])

    def test_boundaries_not_mistaken_for_truncation(self):
        v=windows(1920,960,2,False)[0]
        _,k=v.restore([[0,28,30,70],[20,0,45,33],[v.width-14,40,v.width,60]])
        self.assertEqual(k.tolist(),[True,False,False])

    def test_extraction_and_human_crop_coordinates(self):
        image=np.arange(24*12).reshape(12,24)
        v=Window(-4,2,12,7,24,12,True)
        np.testing.assert_array_equal(v.extract(image),np.c_[image[2:9,20:],image[2:9,:8]])
        boxes,visibility=v.project([[4,3,12,7],[20,1,24,4]])
        np.testing.assert_allclose(visibility,[.5,2/3])
        np.testing.assert_allclose(boxes,[[8,1,12,5],[0,0,4,2]])
        with self.assertRaises(ValueError):
            Window(-1,1,12,7,25,12,True)
        np.testing.assert_allclose(canonical_short([[0,0,498,200]],2000,1000),[133.4])

    def test_single_dominant_boundary_output(self):
        v=windows(2000,1000,2)[0]
        boxes=np.array([[-v.x-4,50,-v.x+16,70],[-v.x-6,50,-v.x+14,70]])
        self.assertFalse(v.restore(boxes)[1].any())
        mapped,keep=v.restore(boxes,min_visible=.8)
        self.assertEqual(keep.tolist(),[True,False])
        np.testing.assert_allclose(mapped[keep],[[0,325,16,345]])
        with self.assertRaises(ValueError):
            v.restore(boxes,min_visible=.5)

    def test_empty_set(self):
        v=windows(1920,960,3)[0]
        self.assertEqual(v.project([])[0].shape,(0,4))
        self.assertEqual(v.restore([])[0].shape,(0,4))


if __name__=='__main__':
    unittest.main()
