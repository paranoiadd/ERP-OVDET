import unittest
import numpy as np
from tools.erp_tiny.sector_prior import QUERIES, SectorPrior, cues, nearby, odds
from tools.erp_tiny.fit_sector_prior import ablation, fit


class SectorTest(unittest.TestCase):
    def setUp(self):
        self.boxes = np.array([[2,.8,0.,0.,8.,9.],[1,.9,3.,2.,5.,6.],
                               [2,.4,98.,0.,102.,9.],[3,.08,0.,0.,8.,4.]])

    def test_wrap_only_when_geometry_allows(self):
        query = np.array([.99])
        full = cues(self.boxes,query,200,100,[2,3])
        flat = cues(self.boxes,query,200,110,[2,3])
        self.assertGreater(full[0,2],0.)
        self.assertLess(flat[0,2],0.)
        np.testing.assert_equal(full[0,:2],[.8,0.])
        np.testing.assert_equal(full[:,3],0.)
        # Unsupported and novel categories cannot affect the prior.
        np.testing.assert_allclose(full,cues(self.boxes[[0,2]],query,200,100,[2,3]))

    def test_centering_and_cyclic_shift(self):
        for h in [100,101]:
            out = cues(self.boxes,QUERIES,200,h,[2,3])
            np.testing.assert_allclose(out[:,2:].mean(0),0,atol=1e-15)
        shifted = self.boxes.copy()
        shifted[:,[2,4]] += 26.
        a = cues(shifted,(QUERIES+.13)%1.,200,100,[2,3])
        np.testing.assert_allclose(a,cues(self.boxes,QUERIES,200,100,[2,3]))
        np.testing.assert_equal(nearby(QUERIES,QUERIES+.125,True).sum(0),2)

    def test_controls_keep_marginal_counts(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(50,8,4))
        y = (x[:,:,-2:]>0.).astype(float)
        x0,y0 = ablation(x,y,'global')
        self.assertFalse(x0[:,:,2:].any())
        np.testing.assert_equal(y,y0)
        _,rot = ablation(x,y,'rotate')
        np.testing.assert_equal(y.sum(1),rot.sum(1))
        self.assertFalse(np.array_equal(y,rot))
        _,shuffle = ablation(x,y,'shuffle')
        np.testing.assert_equal(y.sum(0),shuffle.sum(0))
        self.assertFalse(np.array_equal(y,shuffle))
        self.assertTrue((np.diag(fit(x,y,'sector')[0][2:])>0.).all())
        self.assertFalse(fit(x,y,'global')[0][2:].any())

    def test_coco_adjustment_keeps_order_and_every_coordinate(self):
        from tools.erp_tiny.sector_replay import apply
        prior = SectorPrior('sector',np.array([1]),np.array([2,3]),np.ones((4,1)),np.zeros(1))
        images = [dict(id=1,width=200,height=100),dict(id=7,width=200,height=100)]
        native = [dict(image_id=7,category_id=2,bbox=[0,0,10,11],score=.6)]
        boxes = [dict(image_id=k,category_id=c,bbox=[5,0,4,7],score=.7)
                 for k,c in ((7,1),(1,1),(7,2))]
        out = apply(images,boxes,native,prior)
        self.assertEqual(out[1:],boxes[1:])
        self.assertEqual(dict(out[0],score=.7),boxes[0])
        self.assertGreater(out[0]['score'],.7)
        with self.assertRaises(ValueError):
            apply(images[:1],boxes,native,prior)

    def test_preserve_known_labels_and_localization(self):
        scores = np.array([0,.5,.5,1.])
        np.testing.assert_allclose(odds(scores,[99,99,-99,-99]),[0.,2/3,1/3,1.])
        prior = SectorPrior('sector',np.array([1]),np.array([2,3]),np.ones((4,1)),np.zeros(1))
        out = prior.adjust(self.boxes,self.boxes,200,100)
        np.testing.assert_array_equal(out[[0,2,3]],self.boxes[[0,2,3]])
        np.testing.assert_array_equal(out[:,2:],self.boxes[:,2:])
        self.assertGreater(out[1,1],self.boxes[1,1])
        self.assertEqual(out[1,0],1)
        wrong = self.boxes.copy()
        wrong[0,0] = 0
        with self.assertRaises(ValueError):
            prior.adjust(self.boxes,wrong,200,100)


if __name__=='__main__':
    unittest.main()
