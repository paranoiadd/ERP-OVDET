import io
import unittest

import numpy as np

from tools.erp_tiny.view_evidence import POLICY, VARIANTS, predict, views_by_image
from tools.erp_tiny.view_kept import predict as predict_kept
from tools.erp_tiny.view_reserve_effects import contrast


def sample():
    w,h = 1600,800
    shape = [[1,-1,0,0,0]]+[[1,*s.geometry]for s in POLICY.specs(w,h)]
    n = len(shape)
    packed = dict(views=np.array(shape,dtype=np.int64))
    for key,c in (('rpn',0),('decoded',2),('kept',2)):
        packed[key] = np.tile([720,390,730,400,1.,c],(n,1)).astype(np.float32)
        packed[key+'_offsets'] = np.arange(n+1)
    rows = [dict(image_id=1,category_id=i,bbox=[720.,390.,10.,10.],score=p)
            for i,p in ((2,.2),(3,.7),(71,.3))]
    images = [dict(id=1,width=w,height=h)]
    return packed,rows,images


def stream(packed):
    f = io.BytesIO()
    np.savez_compressed(f,**packed)
    f.seek(0)
    return f


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.novel = list(range(1,19))
        self.z,self.rows,self.images = sample()

    def test_one_pass_and_no_labels(self):
        observed = predict(self.images,self.novel,self.rows,stream(self.z),VARIANTS)
        self.assertEqual(observed['identity'],self.rows)
        self.assertEqual(observed['kept'],observed['uniform'])
        self.assertEqual(observed['evidence'],observed['kept'])
        self.assertGreater(observed['evidence'][0]['score'],.2)
        self.assertLess(observed['evidence'][1]['score'],.7)
        self.assertEqual(observed['protected'][1],self.rows[1])
        self.assertLess(observed['protected'][0]['score'],.5)
        for rows in observed.values():
            self.assertEqual(rows[2],self.rows[2])
            self.assertEqual([r['bbox']for r in rows],[r['bbox']for r in self.rows])
            self.assertEqual([r['category_id']for r in rows],[2,3,71])
        again = predict(self.images,self.novel,self.rows,stream(self.z),('permuted',))
        self.assertEqual(again['permuted'],observed['permuted'])

    def test_ordinary_cached_views_are_sufficient(self):
        native = [dict(self.rows[0],score=1.)]
        wins = np.array([[1,i,2,1.,720,390,730,400] for i in range(len(self.z['views'])-1)])
        result = predict_kept(self.images,self.novel,self.rows,native,wins)
        baseline = predict(self.images,self.novel,self.rows,stream(self.z),('kept',))
        self.assertEqual(result['evidence'],baseline['kept'])
        self.assertEqual(predict_kept(self.images,self.novel,self.rows,[],wins[:0])['evidence'],self.rows)
        with self.assertRaises(ValueError):
            predict_kept(self.images,self.novel,self.rows,native,np.tile(wins[0],(101,1)))
        with self.assertRaises(ValueError):
            predict_kept(self.images,self.novel,self.rows,native,np.array([[1,9,2,.1,720,390,730,400]]))

    def test_incomplete_or_inconsistent_stage(self):
        for code in ('offsets','shape','image','probability','category'):
            z,_,_ = sample()
            if code=='offsets':
                z['rpn_offsets'][1] = 0
            if code=='shape':
                z['views'][1,1] += 1
            if code=='image':
                z['views'][0,0] = 10
            if code=='probability':
                z['decoded'][0,4] = np.nan
            if code=='category':
                z['decoded'][0,5] = 0
            with self.subTest(code=code),self.assertRaises(ValueError):
                list(views_by_image(z,{1:(1600,800)}))

    def test_unpaired_samples_and_equal_weight_seeds(self):
        a = np.zeros((1,4))
        b = np.array([[3.,1.,3.,5.]])
        diff,lo,hi = contrast([a,a],[b,a],1)
        self.assertEqual(diff.tolist(),[1.5])
        self.assertAlmostEqual(lo,.55)
        self.assertAlmostEqual(hi,2.45)
        with self.assertRaises(ValueError):
            contrast([a],[a,b],1)
        with self.assertRaises(ValueError):
            contrast([a],[a+np.nan],1)


if __name__=='__main__':
    unittest.main()
