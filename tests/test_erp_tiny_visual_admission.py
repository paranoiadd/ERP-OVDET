import unittest

import numpy as np

from tools.erp_tiny.visual_admission import LIMIT, bounded, choose, exact, topk


class PriorToCutoff(unittest.TestCase):
    def test_locked_vs_open_have_identical_query(self):
        p = np.asarray([.4,.3,.29,.03])
        labels = np.asarray([1,1,8,1])
        views = []
        def query(index):
            views.append(index.tolist())
            return np.asarray([0.,-LIMIT])
        def run(m):
            return choose(labels,p,np.full(4,12.),2,m,query)
        keep1,scores1,_ = run('after')
        keep2,scores2,_ = run('equal')
        self.assertEqual(views,[[0,1],[0,1]])
        self.assertEqual(keep1.tolist(),[0,1])
        self.assertEqual(keep2.tolist(),[0,2])
        self.assertLess(scores1[1],p[2])
        self.assertEqual(scores2[1],p[2])

    def test_bound_stops_without_requesting_obvious_negatives(self):
        p = np.asarray([.2,.92,.015,.96,.02,.04])
        asked = []
        def get(ix):
            asked.extend(ix.tolist())
            return np.full(len(ix),-LIMIT)
        keep,_,used = exact(p,2,get,step=1)
        self.assertEqual(keep.tolist(),[1,3])
        self.assertEqual(asked,[3,1])
        self.assertEqual(len(used),2)

    def test_full_scan_equivalence_including_ties(self):
        rng = np.random.default_rng(3407)
        for n in (0,1,6,30,173):
            for _ in range(50):
                p = rng.integers(0,11,size=n)/10.
                delta = rng.choice([-LIMIT,0.,LIMIT],size=n)
                slots = int(rng.integers(n+1))
                seen = set()
                def get(index):
                    self.assertTrue(seen.isdisjoint(set(index.tolist())))
                    seen.update(index.tolist())
                    return delta[index]
                selected,actual,asked = exact(p,slots,get,step=3)
                scores = bounded(p,delta)
                expected = topk(scores,slots)
                np.testing.assert_array_equal(selected,expected)
                np.testing.assert_array_equal(scores[expected],actual)
                self.assertEqual(len(asked),len(seen))
                self.assertTrue(set(selected)<=seen)

    def test_empty_slot_and_errors(self):
        p = np.asarray([.21])
        query = lambda x: self.fail('no call for zero slots')
        self.assertEqual(len(exact(p,0,query)[0]),0)
        self.assertEqual(len(choose(np.array([1]),p,np.ones(1),0,'all',query)[2]),0)
        for gain in (np.nan, LIMIT+.01, -LIMIT-.01):
            with self.assertRaises(ValueError):
                exact(p,1,lambda x:np.array([gain]))
        with self.assertRaises(ValueError):
            exact(p,2,query)
        with self.assertRaises(ValueError):
            exact(p,1,query,step=0)
