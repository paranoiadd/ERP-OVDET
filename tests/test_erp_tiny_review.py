import json
from pathlib import Path
from unittest.mock import Mock
import unittest

from tools.erp_tiny.review import validate, verified
from tools.erp_tiny.source_view_replay import combine, detector_rows, digest
from tools.erp_tiny.route_test import matched


class ResultChecks(unittest.TestCase):
    def test_group_names_and_independent_pairs(self):
        valid = dict(comparisons={'two':['one']},slices=['one'],operating=['two'],vocabulary=['one','two'])
        validate(valid)
        for bad in ({'two':['two']},{'two':['one','one']},{'../x':['one']},{'two':[]}):
            with self.assertRaises(ValueError):
                validate(dict(valid,comparisons=bad))
        with self.assertRaises(ValueError):
            validate(dict(valid,operating=['two','two']))

    def test_offline_suffix_keeps_detector_id_and_bundle_safety(self):
        from tools.erp_tiny.evidence import allowed
        from tools.erp_tiny.gate import EXPERIMENT
        name = 'cp_ax_v_focus_band_joint_vote_guard_difference'
        # A postprocessing suffix can extend a local series beyond the remote run limit.
        self.assertGreater(len(name),45)
        self.assertIsNone(EXPERIMENT.fullmatch(name))
        recipe = dict(comparisons={name:['one']},slices=[name],operating=[name],vocabulary=[name])
        validate(recipe)
        self.assertTrue(allowed(name+'/audit.json',Path('.'),set(),False))
        for invalid in ('a'*61, '../'+name, name+' ', 'x\\'+name):
            with self.assertRaises(ValueError):
                validate(dict(recipe,operating=[invalid]))
            self.assertFalse(allowed(invalid+'/audit.json',Path('.'),set(),False))

    def test_existing_scene_comparison_must_match_both_measurements(self):
        names = ('AP_s','AP50_s','AP50')
        left = dict(scores={'Novel_'+n:1. for n in names})
        right = dict(scores={'Novel_'+n:3. for n in names})
        metadata = dict(scope='scene',draws=2000,seed=3407,reference='one',candidate='two',
                        metrics={n:dict(reference=1.,candidate=3.,delta=2.) for n in names})
        path = Mock(spec=Path)
        path.name = 'pair.json'
        path.exists.return_value = False
        self.assertFalse(verified(path,'one','two',left,right))
        path.exists.return_value = True
        path.read_bytes.return_value = json.dumps(metadata).encode()
        self.assertTrue(verified(path,'one','two',left,right))
        with self.assertRaises(ValueError):
            verified(path,'two','one',right,left)
        metadata['metrics']['AP50_s']['delta'] = 0
        path.read_bytes.return_value = json.dumps(metadata).encode()
        with self.assertRaises(ValueError):
            verified(path,'one','two',left,right)

    def test_json_hash_preserves_detector_order(self):
        expected=[dict(image_id=1,bbox=[1.,2.,3.,4.],score=q,category_id=3) for q in (.8,.6)]
        cpu=[dict(image_id=r['image_id'],category_id=r['category_id'],score=r['score'],bbox=r['bbox'])
             for r in expected]
        self.assertEqual(expected,cpu)
        self.assertNotEqual(digest(cpu),digest(expected))
        self.assertEqual(digest(detector_rows(cpu)),digest(expected))
        self.assertNotEqual(digest(detector_rows(cpu[::-1])),digest(expected))
        with self.assertRaises(ValueError):
            detector_rows([dict(cpu[0],area=12.)])

    def test_resolution_routing_preserves_empty_images_and_order(self):
        low = [dict(image_id=i,score=v) for i,v in [(1,.4),(2,.7),(2,.3),(3,.6)]]
        high = [dict(image_id=i,score=v) for i,v in [(2,.6),(1,.3)]]
        chosen = {1:True,2:False,3:True}
        result = combine(low,high,chosen)
        self.assertEqual(result,[high[1],low[1],low[2]])
        matched(low,high,result,chosen)
        with self.assertRaises(ValueError):
            matched(low,high,result[:-1],chosen)
        with self.assertRaises(ValueError):
            matched(low,high,[result[0],result[2],result[1]],chosen)
