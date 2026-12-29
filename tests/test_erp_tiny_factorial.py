import unittest

from tools.erp_tiny.factorial import contrasts


class Factorial(unittest.TestCase):
    def test_did_uses_the_matched_inference_change(self):
        systems = {('world_full','native'):'n', ('world_full','vote'):'v',
                   ('dense','native'):'d', ('dense','vote'):'dv',
                   ('dense_focus','native'):'f', ('dense_focus','vote'):'fv'}
        lookup = {tuple(v[:4]):v[4] for v in contrasts(systems)}
        self.assertEqual(lookup['interaction','dense_focus','dense','vote'],
                         dict(fv=1, f=-1, dv=-1, d=1))
        self.assertEqual(lookup['interaction','dense_focus','world_full','vote'],
                         dict(fv=1, f=-1, v=-1, n=1))
        self.assertEqual(lookup['training','dense_focus','dense','native'], dict(f=1, d=-1))
        self.assertEqual(lookup['inference','dense_focus','dense_focus','vote'], dict(fv=1, f=-1))
        self.assertTrue(all(sum(coef.values())==0 for coef in lookup.values()))

    def test_teacher_crop_interaction_requires_four_models(self):
        systems = {(model,col):model+'_'+col for model in ('world_full','focus','dense','dense_focus')
                   for col in ('native','vote')}
        paired = {tuple(row[:4]):row[4] for row in contrasts(systems)}
        self.assertEqual(paired['training','dense_focus','focus','vote'],
                         dict(dense_focus_vote=1,focus_vote=-1))
        self.assertEqual(paired['density_by_crop','dense_focus','world_full','vote'],
                         dict(dense_focus_vote=1,focus_vote=-1,dense_vote=-1,world_full_vote=1))
        full=paired['density_by_crop_by_inference','dense_focus','world_full','vote']
        self.assertEqual(len(full),8)
        self.assertEqual(sum(full.values()),0)
        self.assertEqual(full['focus_native'],1)
        del systems['focus','vote']
        self.assertFalse(any(kind.startswith('density_by_crop') and col=='vote'
                             for kind, _, _, col, _ in contrasts(systems)))

    def test_unseen_pair_not_imputed(self):
        systems = {('dense','native'):'d', ('dense_focus','native'):'f', ('dense_focus','vote'):'fv'}
        self.assertFalse(any(v[0]=='interaction' for v in contrasts(systems)))
