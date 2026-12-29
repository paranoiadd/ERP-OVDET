import json
from pathlib import Path
import unittest

import numpy as np

from tools.erp_tiny.prepare import DEFAULT, select
from tools.erp_tiny.routing import choose, static_pair
from tools.erp_tiny.size_policy import choose_size


class RoutingTests(unittest.TestCase):
    def test_clustered_votes_do_not_steal_both_windows(self):
        peak=[244,480,256,495,.9]
        proposals=np.asarray([peak]*120+[[745,492,758,510,.85],[1239,500,1260,520,.1]])
        picked=choose(21,2000,1000,[],proposals,'rpn')
        self.assertEqual(picked,(0,1))

    def test_invariant_to_label_and_empty_fallback(self):
        rows=np.array([[4,.8,1244,485,1260,508],[9,.83,1750,482,1763,507]])
        self.assertEqual(choose(56,2000,1000,rows,None,'detections'),(2,3))
        rows[:,0]=71
        self.assertEqual(choose(56,2000,1000,rows,None,'detections'),(2,3))
        for i in range(3):
            self.assertEqual(choose(i,2000,1000,[],[],'rpn'),static_pair(i))
        self.assertEqual(choose(35,2000,1000,[],None,'all'),(0,1,2,3))

    def test_large_or_outside_zero_votes(self):
        proposals=np.asarray([[0,0,1000,1000,.9],[287,48,310,61,.93]])
        self.assertEqual(choose(3,2000,1000,[],proposals,'rpn'),static_pair(3))

    def test_source_free_scale_selection(self):
        self.assertEqual(choose_size(1280,720),'native')
        self.assertEqual(choose_size(1280,720,skip=False),'large')
        self.assertEqual(choose_size(1920,960),'large')
        self.assertEqual(choose_size(2000,1000),'large')
        self.assertEqual(choose_size(3840,2048),'double')
        self.assertEqual(choose_size(3840,2048,'triple'),'triple')

    def test_recipe_does_not_reseed_teacher(self):
        recipe=json.loads(DEFAULT.read_bytes())
        jobs=select(recipe,['t_dense_high','t_dense_focus'],3408)
        self.assertEqual([j['id'] for j in jobs],['teacher','t_dense_focus','t_dense_high'])
        self.assertEqual([j['seed'] for j in jobs],[3407,3408,3408])
        self.assertEqual(select(recipe,['t_control'])[0]['seed'],3407)
        with self.assertRaises(KeyError):
            select(recipe,['absent'])


if __name__=='__main__':
    unittest.main()
