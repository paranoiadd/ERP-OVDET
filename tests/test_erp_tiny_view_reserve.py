"""No detector, GPU or dataset needed for the view reserve tests."""
from types import SimpleNamespace
import unittest

import numpy as np

from tools.erp_tiny.view_reserve import candidate_pool, proposals, select, support, visible
from tools.erp_tiny.view_reserve_replay import build


def det(label=2,p=.2,x=100.,y=100.,size=10.):
    return np.array([label,p,x,y,x+size,y+size],float)


def view(decoded,wide=()):
    a = np.asarray(decoded,float).reshape(-1,6)
    b = np.asarray(wide,float).reshape(-1,6)
    rpn = a.copy()
    rpn[:,0] = 0
    rpn[:,1] = 1.
    return dict(decoded=a,rpn=rpn,wide=b,kept=b[:100])


class TestReserve(unittest.TestCase):
    def test_physical_edge_except_artificial_cut(self):
        spec = SimpleNamespace(roi=SimpleNamespace(y=100,height=50,image_height=500),scale=(2.,2.))
        a = np.array([det(x=0,y=102),det(y=101),det(y=139),det(y=0),det(size=0)])
        np.testing.assert_array_equal(visible(a,spec),[True,False,False,False,False])
        np.testing.assert_array_equal(visible(a,None),[True,True,True,True,False])

    def test_correct_rank_before_class_filter(self):
        boxes = np.array([det(1,.5) for _ in range(310)])
        boxes[[99,100,299,300],0] = 2
        got = proposals(view([],boxes),None,[2])
        self.assertEqual(len(got),2)
        broken = view([],boxes)
        broken['kept'] = boxes[:90]
        with self.assertRaises(ValueError):
            proposals(broken,None,[2])

    def test_admission_preserves_high_scores_and_budget(self):
        a = np.array([det(p=.9),det(p=.02,x=200)])
        b = np.array([det(p=.8),det(p=.07,x=300),det(p=.03,x=300)])
        pool = candidate_pool(a,b,1600,800)
        self.assertEqual(len(pool),3)
        signal = np.zeros(3)
        unchanged,n = select(pool,2,signal,'identity',0)
        np.testing.assert_array_equal(unchanged,a)
        self.assertEqual(n,0)
        changed,n = select(pool,2,signal,'slots',0)
        self.assertEqual(n,1)
        np.testing.assert_array_equal(changed,[a[0],b[1]])
        pool[-1,1] = .02
        np.testing.assert_array_equal(select(pool,2,signal,'slots',1)[0],a)

    def test_agreement_and_rivalry_with_smoothed_vote(self):
        a = np.array([det(),det(3),det(1,x=800),det(2,x=500,size=120)])
        v = view([det(p=.8),det(p=.9,x=500,size=120)])
        expected = [.4,-.4,0.,0.]
        score = support(a,[(v,None)],1600,800)
        np.testing.assert_allclose(score,expected)
        out,n = select(a,len(a),score,'evidence',1)
        self.assertEqual(n,0)
        np.testing.assert_array_equal(a[:,2:],out[:,2:])
        self.assertGreater(out[0,1],a[0,1])
        self.assertLess(out[1,1],a[1,1])
        np.testing.assert_array_equal(out[2:],a[2:])
        with self.assertRaises(ValueError):
            support(a,[(dict(v,rpn=v['rpn'][:1]),None)],1600,800)

    def test_base_slots_and_empty_tail(self):
        geo = SimpleNamespace(wh=[[1600,800]],order={1:0},novel={2,3})
        source = [dict(image_id=1,category_id=k,score=.2,bbox=[100.,100.,10.,10.])for k in (1,2,3)]
        views = {1:[(view([det(p=.8)]),None)]}
        modes = ('identity','slots','evidence','combined','permuted')
        result,counts = build(source,geo,views,{},modes)
        self.assertFalse(any(counts.values()))
        self.assertEqual(result['identity'],source)
        self.assertEqual(result['slots'],source)
        self.assertEqual(result['combined'],result['evidence'])
        for r in result.values():
            self.assertEqual(r[0],source[0])
            self.assertEqual(len(r),len(source))
            self.assertEqual([a['bbox'] for a in r],[a['bbox'] for a in source])


if __name__=='__main__':
    unittest.main()
