import unittest

from tools.erp_tiny.warm_effects import contrasts


class WarmEndpoints(unittest.TestCase):
    def test_same_evidence_location_and_weight_interactions(self):
        arms = ('micro_weight_views_both','micro_weight_shuffled_both','micro_weight_size_both',
                'micro_weight_views_cls','micro_weight_views_reg','micro_focus',
                'dense_weight_views_both','dense_focus')
        items = {(r,p):r+'_'+p for r in arms for p in ('native','fixed3')}
        d = {tuple(x[:4]):x[-1] for x in contrasts(items)}
        self.assertEqual(d['view_position','micro_weight_views_both','micro_weight_shuffled_both','fixed3'],
                         {'micro_weight_views_both_fixed3':1,'micro_weight_shuffled_both_fixed3':-1})
        self.assertEqual(d['cls_by_reg','micro_weight_views_both','micro_weight_views_reg','native'],
                         {'micro_weight_views_both_native':1,'micro_weight_views_cls_native':-1,
                          'micro_weight_views_reg_native':-1,'micro_focus_native':1})
        self.assertEqual(d['teacher_by_weight','micro_weight_views_both','dense_weight_views_both','fixed3'],
                         {'micro_weight_views_both_fixed3':1,'micro_focus_fixed3':-1,
                          'dense_weight_views_both_fixed3':-1,'dense_focus_fixed3':1})

    def test_matched_bag_controls(self):
        groups = ('dense','dense_bag_tight','dense_bag_context','dense_bag_shift')
        results = {(r,p):r+'_'+p for r in groups for p in ('native','vote')}
        out = {tuple(x[:4]):x[4] for x in contrasts(results)}
        self.assertEqual(out['small_bag','dense_bag_tight','dense','native'],
                         dict(dense_bag_tight_native=1,dense_native=-1))
        self.assertEqual(out['bag_position','dense_bag_tight','dense_bag_shift','vote'],
                         dict(dense_bag_tight_vote=1,dense_bag_shift_vote=-1))
        self.assertEqual(out['bag_extent','dense_bag_context','dense_bag_tight','native'],
                         dict(dense_bag_context_native=1,dense_bag_tight_native=-1))

    def test_equal_steps_and_precise_start(self):
        systems = {(r, p): r+'_'+p for r in (
            'original90','crop90','control','dense','dense_focus','dense_recover',
            'next_dense','next_dense_focus','next_dense_recover') for p in ('native','vote')}
        out = {tuple(v[:4]): v[4] for v in contrasts(systems)}
        self.assertEqual(out['remove_crop','next_dense','next_dense_focus','vote'],
                         {'next_dense_vote':1,'next_dense_focus_vote':-1})
        self.assertEqual(out['frames_by_start','next_dense_recover','dense_recover','native'],
                         {'next_dense_recover_native':1,'next_dense_native':-1,
                          'dense_recover_native':-1,'dense_native':1})
        self.assertEqual(out['extra_schedule_by_inference','next_dense_focus','crop90','vote'],
                         {'next_dense_focus_vote':1,'next_dense_focus_native':-1,
                          'crop90_vote':-1,'crop90_native':1})
        self.assertTrue(all(sum(d.values())==0 for d in out.values()))

    def test_no_inference_transfer_assumed(self):
        systems = {('original90','native'):'a',('control','native'):'b',('control','vote'):'c'}
        self.assertEqual(list(contrasts(systems)),
                         [('extra_schedule','control','original90','native',{'b':1,'a':-1})])

    def test_zoom_teacher_preserves_crop_setting(self):
        cases = {('dense_focus','native'):'a',('micro_focus','native'):'b',('dense','native'):'c'}
        zoom = [r[4] for r in contrasts(cases) if r[0]=='zoom_teacher']
        self.assertEqual(zoom,[{'b':1,'a':-1}])


if __name__ == '__main__':
    unittest.main()
