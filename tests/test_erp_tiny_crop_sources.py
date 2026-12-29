"""Guard the two independent sources and paired seeds in the crop experiment."""
import json
from pathlib import Path
import unittest

from tools.erp_tiny.crop_sources import CROSSED, ORIGINAL, choose, expected
from tools.erp_tiny.prepare import DEFAULT, select


class CropSources(unittest.TestCase):
    def test_swap_only_one_role(self):
        dense = '1'*64
        for config, targets, windows in [
                ('focus', ORIGINAL, ORIGINAL),
                ('dense_target_only', dense, ORIGINAL),
                ('dense_window_only', ORIGINAL, dense),
                ('dense_focus', dense, dense)]:
            with self.subTest(config=config):
                self.assertEqual(expected(config,dense),
                                 dict(supervision_sha256=targets, window_sha256=windows))
                if config in CROSSED:
                    self.assertEqual(choose(config, ORIGINAL, dense), (targets,windows))
        with self.assertRaises(ValueError):
            choose('focus', 'original', 'dense')
        with self.assertRaises(ValueError):
            choose(CROSSED[0], Path('teacher.json'), 'teacher.json')
        with self.assertRaises(ValueError):
            expected(CROSSED[1], ORIGINAL)

    def test_standalone_recipe_includes_both_teachers_and_correct_seed(self):
        recipe = json.loads((DEFAULT.parent/'crop_sources.json').read_bytes())
        jobs = select(recipe)
        self.assertEqual(len(jobs),39)
        for seed in (3407,3408,3409):
            arms = [j for j in jobs if j['action']=='train' and j['seed']==seed]
            self.assertEqual({j['config'] for j in arms},
                             {'control','dense','focus','dense_focus',*CROSSED})
            for j in arms:
                with self.subTest(name=j['id']):
                    self.assertEqual((j['steps'],j['source'],j['profile']),(4000,'last','native'))
                    endpoint, = (r for r in jobs if r['source']==j['id'])
                    self.assertEqual((endpoint['profile'],endpoint['seed']),('combo30',seed))
                    chain = select(recipe,[endpoint['id']])
                    self.assertEqual([r['id'] for r in chain[-2:]], [j['id'],endpoint['id']])
                    self.assertEqual('teacher' in {r['id'] for r in chain},'dense' in j['config'])
        smoke = [j for j in jobs if j['action']=='smoke']
        self.assertEqual({j['config'] for j in smoke},set(CROSSED))
        self.assertTrue(all(j['steps']==32 for j in smoke))
