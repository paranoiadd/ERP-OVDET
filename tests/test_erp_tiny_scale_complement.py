import unittest
from pathlib import Path
import json

import numpy as np

from tools.erp_tiny.bag_effects import ARMS, STAGES, comparisons
from tools.erp_tiny.prepare import select, manifest
from tools.erp_tiny.scale_complement import CASES, combine, match
from tools.erp_tiny.scale_complement_replay import complementary, process


class TestScaleComplement(unittest.TestCase):
    def setUp(self):
        self.head = np.array([[5,.8,10.,15.,19.,24.],[5,.2,18.,15.,27.,24.],
                              [5,.1,50.,60.,54.,64.],[5,.3,600.,400.,680.,520.]])
        self.fine = np.array([[5,.8,11.,15.,20.,24.],[5,.9,100.,50.,106.,56.],
                              [5,.99,400.,400.,510.,500.],[5,.9,600.,400.,680.,520.]])
        self.shape = 1920,960

    def test_budget_and_separation(self):
        head = self.head.copy()
        for mode in CASES:
            out,stats = combine(head,self.fine,*self.shape,mode)
            self.assertEqual(out.shape,head.shape)
            self.assertEqual(stats['swaps'],int(mode in ('replace','joint','boxes')))
            if mode in ('repeat','repeat_iou','joint'):
                self.assertGreater(out[0,1],head[0,1])
                self.assertAlmostEqual(out[3,1],head[3,1])
            if mode=='boxes':
                self.assertGreater(out[0,2],head[0,2])
                self.assertLessEqual(out[0,2],11.)
            if stats['swaps']:
                self.assertEqual(out[2,2],100.)
            if mode=='identity':
                np.testing.assert_array_equal(out,head)
        np.testing.assert_array_equal(head,self.head)

    def test_same_class_one_to_one_and_no_double_use(self):
        a = self.head[[0,0,0]].copy()
        a[1,2::2] += 2.
        a[2,0] = 10.
        idx,score,unique = match(a,self.fine,*self.shape)
        self.assertEqual(sum(idx>=0),1)
        self.assertEqual(idx[2],-1)
        self.assertEqual(score[2],0.)
        np.testing.assert_array_equal(unique,[False,True,True,True])
        # Same geometry, different label is not confirmation.
        b = self.fine.copy()
        b[:,0] = 10.
        out,stats = combine(self.head,b,*self.shape,'repeat')
        np.testing.assert_array_equal(out,self.head)
        self.assertEqual(stats['confirmed'],0)

    def test_read_only_unused_views(self):
        views = [{7:np.array([[c,.5,0.,0.,1.,1.]])} for c in (2,3,4)]
        small,n = complementary(views,7,1920,960)
        self.assertEqual(n,1)
        self.assertEqual(small[0,0],4)
        large,n = complementary(views,7,3840,2048)
        self.assertEqual(n,2)
        np.testing.assert_array_equal(large[:,0],[2,3])

    def test_unchanged_base_and_per_image_budget(self):
        class Geo:
            order = {1:0,2:1}
            novel = {5,10}
            wh = np.array([[1920,960],[1920,960]])
        rows = [dict(image_id=i,category_id=c,score=.1,bbox=[10.,10.,20.,20.])
                for i,c in ((1,1),(1,5),(2,3))]
        out,stats = process(rows,{1:self.fine,2:self.fine},Geo(),'joint')
        self.assertEqual([r['image_id'] for r in out],[1,1,2])
        self.assertIs(out[0],rows[0])
        self.assertIs(out[2],rows[2])
        self.assertEqual(stats['swaps'],1)

    def test_strict_inputs_and_empty(self):
        for q in (self.head*float('nan'),self.head[:,:5],self.head*2.):
            with self.assertRaises(ValueError):
                combine(q,self.fine,*self.shape,'repeat')
        for mode in CASES:
            out,_ = combine(self.head,self.fine[:0],*self.shape,mode)
            np.testing.assert_array_equal(out,self.head)
            out,_ = combine(self.head[:0],self.fine,*self.shape,mode)
            self.assertEqual(out.shape,(0,6))

    def test_reproduction_plan_and_contrasts(self):
        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root/'configs/baron/ov_erp/tiny/student_reproduce.json').read_bytes())
        self.assertEqual(len(select(cfg,None,None)),74)
        for j in cfg['queue']:
            if j['profile']=='combo_nested_prior_budget_protected':
                jobs = select(cfg,[j['id']],None)
                self.assertEqual(len(jobs),6)
                self.assertEqual(jobs[-1],j)
                self.assertEqual(jobs[2]['id'],j['source'])
                self.assertTrue(all(x['seed']==j['seed'] for x in jobs[2:]))
                self.assertEqual(jobs[2]['steps'],4000)
        files = manifest()
        for k in ('admission','sector_prior','sector_size','student_prior'):
            self.assertIn('tools/erp_tiny/'+k+'.py',files)
        valid = {a+'_'+b for a in ARMS for b in STAGES}
        pairs = list(comparisons())
        self.assertEqual(len({(a,b) for a,b,_ in pairs}),66)
        for a,b,c in pairs:
            self.assertEqual(sum(c.values()),0)
            self.assertTrue(set(c)<=valid)
