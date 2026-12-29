import json
import unittest

import numpy as np

from tools.erp_tiny.pair_infer import verify_world
from tools.erp_tiny.peer_replay import process
from tools.erp_tiny.prepare import DEFAULT, select
from tools.erp_tiny.slot_audit import classify
from tools.erp_tiny.student_peers import evaluate
from tools.erp_tiny.teacher_effects import contrasts


class TestTeacherPair(unittest.TestCase):
    def test_expected_fusion_dependencies(self):
        src = DEFAULT.parent
        all_views = json.loads((src/'student_four.json').read_bytes())
        budget = json.loads((src/'student_reproduce.json').read_bytes())
        self.assertEqual(all_views['queue'][:len(budget['queue'])],budget['queue'])
        self.assertEqual(len(select(all_views)),110)
        for seed in ('','_3408','_3409'):
            chosen = select(all_views,['sel_rb_tight'+seed+'_protected',
                                      'vb_tight_band_joint'+seed,'zb_tight_band45'+seed])
            self.assertEqual(len(chosen),8)
            self.assertEqual(chosen[-1]['profile'],'combo_band45')
            self.assertEqual(chosen[-2]['profile'],'combo_nested_band_joint')
            self.assertEqual(chosen[0]['config'],'teacher')
            self.assertEqual(chosen[1]['steps'],90000)
            self.assertEqual(chosen[2]['steps'],4000)
            self.assertEqual(len({j['source'] for j in chosen[3:]}),1)
        cfg = json.loads((src/'teacher_series.json').read_bytes())
        terms = list(contrasts(cfg))
        self.assertEqual(len(terms),39)
        self.assertTrue(all(sum(formula.values())==0 for _,_,formula in terms))

    def test_no_overlap_in_error_types(self):
        iou = np.array([[.8,.1],[.7,.6],[.3,.55],[.38,.2],[.1,.3],[.09,.2]])
        truth = np.full(6,5)
        hit = np.array([True,False,False,False,False,False])
        masks = classify(iou,np.array([5,25]),truth,hit)
        self.assertEqual(list(masks),['hit','conflict','other_label','same_near','other_near','no_overlap25'])
        np.testing.assert_array_equal(np.asarray(list(masks.values())),np.eye(6,dtype=bool))
        groups = classify(np.zeros((2,0)),np.empty(0),truth[:2],np.zeros(2,bool))
        self.assertEqual(groups['no_overlap25'].sum(),2)
        with self.assertRaises(ValueError):
            classify(iou,np.array([5,25]),truth,~hit)

    def test_froc_means_have_distinct_ids(self):
        cfg = json.loads((DEFAULT.parent/'small_froc.json').read_bytes())
        ids = set(cfg['jobs'])
        groups = set(cfg['seeds'])
        self.assertEqual(len(ids),len(cfg['jobs']))
        self.assertFalse(ids&groups)
        self.assertTrue(all(len(set(r))==3 and set(r)<=ids for r in cfg['seeds'].values()))
        self.assertTrue(all(a in groups and b in groups for a,b in cfg['meanPairs']))
        self.assertTrue(all(a in ids and b in ids for a,b in cfg['pairs']))

    def test_teacher_vocabulary_and_history(self):
        images = [dict(file_name='view.jpg')]
        info = dict(vocabulary=['bus','bottle'],role='inference_only',size=1280,score_min=.1)
        doc = dict(info=info,predictions={'view.jpg':{}})
        verify_world(doc,images,info['vocabulary'])
        with self.assertRaises(ValueError):
            verify_world(doc,images,info['vocabulary'][::-1])
        with self.assertRaises(ValueError):
            verify_world(doc,images+images,info['vocabulary'])
        with self.assertRaises(ValueError):
            verify_world(dict(doc,info=dict(info,role='train')),images,info['vocabulary'])


class TestPeerDetector(unittest.TestCase):
    def setUp(self):
        self.head = np.array([[5,.9,10.,50.,16.,56.],[5,.1,100.,100.,109.,108.]])
        self.left = np.array([[5,.89,11.,50.,17.,56.],[5,.8,290.,240.,296.,246.]])
        self.right = np.array([[5,.94,11.,50.,17.,57.],[5,.75,289.,240.,295.,246.]])
        self.shape = (1333,800)

    def test_identity_and_slot_count(self):
        bank,stats = evaluate(self.head,self.head,self.head,*self.shape)
        for value in bank.values():
            np.testing.assert_array_equal(value,self.head)
        self.assertEqual(stats['unanimous'],2)
        bank,stats = evaluate(self.head,self.left,self.right,*self.shape)
        self.assertEqual(stats['replaced'],1)
        self.assertEqual(stats['supported'],1)
        self.assertEqual(len(bank['proposals']),2)
        self.assertGreater(bank['proposals'][1,2],280.)
        self.assertAlmostEqual(bank['scores'][1,1],.1/3)
        self.assertAlmostEqual(bank['proposals'][1,1],1.55/3)
        np.testing.assert_array_equal(bank['scores'][:,2:],self.head[:,2:])
        np.testing.assert_array_equal(bank['positions'][:,1],self.head[:,1])

    def test_no_single_peer_insertion_and_protected_base(self):
        other = self.right.copy()
        other[1,0] = 7
        bank,stats = evaluate(self.head,self.left,other,*self.shape)
        self.assertEqual(stats['replaced'],0)
        np.testing.assert_array_equal(bank['both'],bank['proposals'])
        base = dict(image_id=1,category_id=1,bbox=[12.,23.,45.,60.],score=.56)
        out,stats = process([[base],[],[]],{1:self.shape},{5})
        self.assertTrue(all(x==[base] for x in out.values()))


if __name__=='__main__':
    unittest.main()
