import unittest

import numpy as np

from tools.erp_tiny.admission import SETTINGS, candidates, priority, select
from tools.erp_tiny.fusion import merge
from tools.erp_tiny.quality import vote


class BoxAdmission(unittest.TestCase):
    def test_uncapped_stream_matches_the_guarded_detector(self):
        rng = np.random.default_rng(3)
        for count in (0,1,16,100):
            for w,h in ((2000,1000),(3840,2048)):
                raw = []
                for k in range(3):
                    corners = rng.random((count,2))*[w-150,h-150]
                    size = 5.+rng.random((count,2))*65.
                    data = np.column_stack((rng.integers(1,5,count),rng.random(count),corners,corners+size))
                    if k and count>2:
                        data[:3]=raw[0][:3]
                        data[:3,1] *= [.3,.7,1.]
                    raw.append(data)
                before=[a.copy() for a in raw]
                actual=candidates(raw,w,h)
                np.testing.assert_equal(actual[:100],vote(raw,('native','double','triple'),w,h))
                np.testing.assert_equal(candidates(raw[:2],w,h)[:100],merge(*raw[:2],w,h,'support'))
                for old,new in zip(before,raw):
                    np.testing.assert_equal(old,new)
                if count==100:
                    self.assertGreater(len(actual),100)

    def test_seam_only_when_two_to_one(self):
        boxes=np.array([[1.,.9,0.,10.,4.,20.],[1.,.8,196.,11.,200.,21.],[2.,.7,196.,9.,199.,19.]])
        wrap=priority(boxes,200,100,'local')
        flat=priority(boxes,200,120,'local')
        self.assertLess(wrap[1],flat[1])
        self.assertEqual(flat[1],.8)
        self.assertEqual(wrap[2],.7)
        np.testing.assert_equal(priority(boxes,200,100,'class'),priority(boxes,200,120,'class'))

    def test_protect_base_and_tie_order(self):
        head=np.array([[3,.1,2*i,1,2*i+1,5] for i in range(100)])
        head[-2:,0]=1
        tail=np.array([[3,.98,10,10,12,14],[1,.8,20,10,21,14],[2,.1,25,11,26,14]])
        use=select(head,tail,200,100,[1,2],SETTINGS['protected'])
        self.assertEqual(len(use),100)
        np.testing.assert_equal(use,np.r_[np.arange(99),101])
        base=head.copy()
        base[:,0]=3
        np.testing.assert_equal(select(base,tail,200,100,[1,2],SETTINGS['novel_neighborhood']),np.arange(100))
        self.assertTrue(100 in select(head,tail,200,100,[1,2],SETTINGS['late']))
        np.testing.assert_equal(select(head,tail,200,100,[1,2],SETTINGS['sector_only']),np.arange(100))
        with self.assertRaises(ValueError):
            select(head[:12],tail,200,100,[1,2],SETTINGS['late'])


if __name__=='__main__':
    unittest.main()
