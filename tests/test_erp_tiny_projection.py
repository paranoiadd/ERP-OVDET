import math
import unittest

import numpy as np

from tools.erp_tiny.projection import Camera, HEIGHT, MODES, VIEWS, WIDTH, choose_projection


class Projection(unittest.TestCase):
    def test_source_and_budget(self):
        self.assertEqual(choose_projection(1280,720),'native')
        self.assertEqual(choose_projection(3840,2048),'triple')
        self.assertEqual(choose_projection(1920,960),'projected')
        self.assertEqual(choose_projection(2000,1000),'projected')
        self.assertEqual(choose_projection(1920,1080),'double')
        with self.assertRaises(ValueError):
            Camera(1920,1080,'perspective')
        self.assertLess(abs(VIEWS*HEIGHT*WIDTH/(2688*1344)-1),.003)

    def test_inverse_bounds_cover_full_perimeter(self):
        rects=np.array([[260.,37.,690.,363.],[112.,372.,501.,513.],[320.,133.,922.,530.]])
        for mode in MODES:
            c=Camera(2000,1000,mode)
            bounds,valid=c.restore(rects,2)
            self.assertTrue(valid.all())
            for r,expected in zip(rects,bounds):
                x0,y0,x1,y1=r
                x=np.linspace(x0,x1,2001)
                y=np.linspace(y0,y1,2001)
                edges=np.concatenate([np.stack((x,y*0+y0)),np.stack((x,y*0+y1)),
                                      np.stack((x*0+x0,y)),np.stack((x*0+x1,y))],axis=1)
                yaw,pitch=c.angles(*edges)
                sx,sy=(.5+yaw/(2*np.pi))*2000,(.5+pitch/np.pi)*1000
                np.testing.assert_allclose(expected,[sx.min(),sy.min(),sx.max(),sy.max()],atol=.00015)
            self.assertEqual(c.restore(np.empty((0,4)),1)[0].shape,(0,4))

    def test_center_ownership_seam_and_polarity(self):
        for mode in MODES:
            c=Camera(1920,960,mode)
            for i in range(VIEWS):
                boxes=np.array([[502.,330.,522.,374.],[1.,350.,10.,370.],[6.,346.,16.,360.]])
                out,mask=c.restore(boxes,i)
                self.assertEqual(mask.tolist(),[True,False,False])
                self.assertAlmostEqual((out[0,0]+out[0,2])/2,1920*(i+.5)/5,places=3)
                self.assertAlmostEqual((out[0,1]+out[0,3])/2,480,places=3)
            seam_box=np.array([[50.,270.,430.,410.]])
            self.assertFalse(c.restore(seam_box,0)[1][0])
            self.assertTrue(c.restore(seam_box,2)[1][0])

    def test_pinhole_and_footprint_have_identical_support(self):
        p=Camera(1920,960,'perspective')
        u=Camera(1920,960,'footprint')
        theta=np.linspace(-math.pi/4,math.pi/4,61)
        for y in [0.,145.,HEIGHT]:
            a=p.angles(WIDTH*(1+np.tan(theta))/2,y)
            b=u.angles(WIDTH*(.5+theta*2/math.pi),y)
            np.testing.assert_allclose(a,b,atol=1.e-12)
        # Known equatorial pinhole rays, including extrema interior to the top edge.
        x,y=p.angles(0.,0.)
        self.assertAlmostEqual(x,-math.pi/4)
        self.assertAlmostEqual(y,math.atan(-HEIGHT/WIDTH/math.sqrt(2)))
        rect,valid=p.restore([[102.,120.,922.,450.]],2)
        self.assertTrue(valid[0])
        self.assertAlmostEqual(rect[0,1],960*(.5+math.atan((240-HEIGHT)/WIDTH)/math.pi),places=4)

    def test_grid_samples_pixel_centers_with_periodic_halo(self):
        for mode in MODES:
            c=Camera(1920,960,mode)
            grid=c.sampling_grid()
            self.assertEqual(grid.shape,(VIEWS,HEIGHT,WIDTH,2))
            self.assertTrue(np.isfinite(grid).all() and np.abs(grid).max()<=1)
            for i,x,y in ((0,0,100),(1,490,435),(4,WIDTH-1,HEIGHT-1)):
                a,b=c.angles(x+.5,y+.5)
                sx=(grid[i,y,x,0]+1)*1922/2-1
                sy=(grid[i,y,x,1]+1)*960/2
                self.assertAlmostEqual(sx,((i+.5)/5+a/(2*math.pi))%1*1920,delta=.0002)
                self.assertAlmostEqual(sy,(.5+b/math.pi)*960,delta=.0002)


if __name__=='__main__':
    unittest.main()
