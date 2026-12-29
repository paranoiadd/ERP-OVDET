import importlib.util
import unittest
import numpy as np
from tools.erp_tiny.latitude import LatitudeMap, edges


class LatitudeTests(unittest.TestCase):
    def test_monotonic_symmetry_and_budget(self):
        for w,h in ((1920,960),(2000,1000),(3840,2048),(1280,720),(1307,697)):
            for zoom in [4/3,2.]:
                a=LatitudeMap(w,h,zoom)
                x,y=edges(a)
                self.assertTrue((np.diff(y)>0).all())
                np.testing.assert_allclose(a.source_y(y),x,atol=1e-7)
                np.testing.assert_allclose(y+y[::-1],a.shape[0],atol=1e-6)
                self.assertAlmostEqual(a.background_density,.21875)
                ow=a.shape[1]
                slope=np.diff(y)[h//2]
                self.assertLess(abs(slope-ow/w),.002)
                budget=zoom*.75*min(1333/w,800/h)
                self.assertLess(abs(a.shape[0]*a.shape[1]/(w*h*budget**2)-1),.003)

    def test_inverse_and_no_transposition(self):
        a=LatitudeMap(1920,960,2)
        b=np.array([[0,0,1920,960],[70,352,115,374],[1.54,583.1,24.7,752.4]])
        proj=a.project(b)
        rec,valid=a.restore(proj)
        np.testing.assert_allclose(rec,b,atol=1e-6)
        self.assertTrue(valid.all())
        self.assertEqual(a.restore([])[0].shape,(0,4))
        self.assertFalse(a.restore([[25,60,25,98]])[1].any())

    def test_crop_edges_and_control_shape(self):
        cut=LatitudeMap(2000,1000,2,mode='cut')
        inp=[[0,0,60,24],[100,98,220,104]]
        recovered,mask=cut.restore(inp)
        self.assertEqual(mask.tolist(),[False,True])
        self.assertAlmostEqual(recovered[0,1],218.75)
        self.assertEqual(cut.shape,LatitudeMap(2000,1000,2,mode='flat').shape)
        self.assertEqual(cut.shape,LatitudeMap(2000,1000,2,mode='focus').shape)
        with self.assertRaises(ValueError):
            LatitudeMap(2000,1000,2,ratio=.42)

    @unittest.skipUnless(importlib.util.find_spec('cv2'),"OpenCV required for row sampling")
    def test_bilinear_pixel_centers(self):
        a=LatitudeMap(1920,960,2,mode='focus')
        image=np.broadcast_to(np.arange(960,dtype=np.float32)[:,None],(960,1920)).copy()
        resized=a.resample(image)
        col=resized[:,1333]
        y=a.source_y(np.arange(a.shape[0])+.5)-.5
        np.testing.assert_allclose(col,y,atol=.017)


if __name__=='__main__':
    unittest.main()
