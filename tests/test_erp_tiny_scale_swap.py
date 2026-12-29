import itertools
import unittest

import numpy as np

from tools.erp_tiny.scale_swap import mix
from tools.erp_tiny.score_export import quantize


class ScaleSwap(unittest.TestCase):
    def setUp(self):
        self.data = {
            key: {view: {8:np.array([[base+k, .41, 40*k, 20, 40*k+10, 30]])}
                  for k,view in enumerate(['native','large','double','triple'], 1)}
            for key,base in [('d', 0), ('f', 10)]}

    def test_eight_assignments_always_keep_the_view_budget(self):
        for choice in itertools.product('df', repeat=3):
            for width, indices in [(1000,[1]), (1920,[1,2,3]), (3840,[1,3,4])]:
                expected = [k + 10*int(name=='f') for name,k in zip(choice,indices)]
                rows, n = mix(choice, self.data, 8, width, width//2)
                self.assertEqual(n, len(indices))
                self.assertEqual([r['category_id'] for r in rows], expected)
                self.assertTrue(all(r['score']==float(np.float32(.41)) for r in rows))

    def test_float32_rounding_explains_rank_ties_without_changing_boxes(self):
        items = [dict(score=p, image_id=i, bbox=[1.,2.,3.,4.]) for i,p in
                 [(1620,.9998203931082651),(3974,.9998204185744293)]]
        cast = quantize(items)
        self.assertNotEqual(items[0]['score'], items[1]['score'])
        self.assertEqual(cast[0]['score'], cast[1]['score'])
        self.assertEqual(cast[0]['bbox'], items[0]['bbox'])
        self.assertEqual([z['image_id'] for z in cast], [1620,3974])
        self.assertEqual(quantize(cast), cast)
