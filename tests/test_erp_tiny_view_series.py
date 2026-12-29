import unittest

from tools.erp_tiny.view_series import BAG_PAIRS, ORIGINAL, contrasts, extra_effects, keys, paired_job


class PairedViews(unittest.TestCase):
    def setUp(self):
        train = dict(id='t_dense', source='last', action='train', config='dense', seed=3407,
                     steps=4000, profile='native')
        deploy = dict(id='i_d_vote', source=train['id'], action='infer', config='world_full',
                      seed=3407, profile='combo_multi_vote')
        self.parent = dict(job=train, input_sha256=ORIGINAL, checkpoint_sha256='abc')
        self.child = dict(job=deploy, input_sha256='abc')

    def validate(self, parent, child):
        paired_job(parent, child, self.parent['job'], self.child['job'],
                   3407, 'dense', 'combo_multi_vote')

    def test_paired_inputs(self):
        self.validate(self.parent, self.child)
        for key, value in (('source','t_control'),('profile','combo_scene'),('seed',3408)):
            child = dict(self.child, job=dict(self.child['job'], **{key:value}))
            with self.assertRaises(ValueError):
                paired_job(self.parent, child, self.parent['job'], child['job'],
                           3407, 'dense', 'combo_multi_vote')
        with self.assertRaisesRegex(ValueError, 'lineage'):
            self.validate(self.parent, dict(self.child, input_sha256='def'))
        with self.assertRaisesRegex(ValueError, 'lineage'):
            self.validate(dict(self.parent, input_sha256='def'), self.child)

    def test_constant_budget_is_a_separate_cell(self):
        policies = dict(vote='combo_multi_vote',scene='combo_scene',fixed3='combo30')
        out = {(arm, view):weights for arm,view,weights in contrasts(policies)}
        self.assertEqual(len(out),30)
        self.assertEqual(out['r_vs_d','fixed3_minus_scene'],
                         {'r_fixed3':1,'d_fixed3':-1,'r_scene':-1,'d_scene':1})
        self.assertEqual(out['d_vs_c','fixed3'], {'d_fixed3':1, 'c_fixed3':-1})
        self.assertTrue(all(sum(row.values())==0 for row in out.values()))

    def test_arm_and_interaction_contrasts(self):
        coef = {(arms, views):delta for arms, views, delta in contrasts()}
        self.assertEqual(len(coef), 18)
        self.assertTrue(all(sum(w.values())==0 for w in coef.values()))
        self.assertEqual(coef['d_vs_c','vote'], {'d_vote':1, 'c_vote':-1})
        self.assertEqual(coef['r_vs_d','scene_minus_vote'],
                         {'r_scene':1, 'd_scene':-1, 'r_vote':-1, 'd_vote':1})

    def test_new_view_contrasts_keep_training_fixed(self):
        effects = {(a,b):c for a,b,c in extra_effects(['c','d','r'])}
        self.assertEqual(effects['r_deployment','resthin_pair_minus_thin_pair'],
                         {'r_resthin_pair':1,'r_thin_pair':-1})
        for (tag,_),weights in effects.items():
            self.assertEqual(set(k.split('_')[0] for k in weights),{tag[0]})
            self.assertEqual(sum(weights.values()),0)
        self.assertEqual(keys('r','dense_recover',3409,'resthin_pair'),
                         ('t_dense_recover_3409','i_r_resthin_pair_3409'))

    def test_return_uses_the_crop_parent_for_all_three_arms(self):
        from tools.erp_tiny.view_series import RETURN_ARMS, RETURN_HASH, RETURN_PARENT, RETURN_PAIRS
        policies = dict(fixed3='combo30',scene='combo_scene')
        for tag, arm in RETURN_ARMS.items():
            for policy, profile in policies.items():
                train, deploy = keys(tag,arm,3408,policy)
                self.assertEqual((train,deploy),('r_'+tag+'_3408','r_'+tag+'_'+policy+'_3408'))
                a = dict(self.parent['job'],id=train,seed=3408,source=RETURN_PARENT,config=arm)
                b = dict(self.child['job'],id=deploy,seed=3408,source=train,profile=profile)
                args = (dict(self.parent,job=a,input_sha256=RETURN_HASH),dict(self.child,job=b),
                        a,b,3408,arm,profile)
                paired_job(*args,RETURN_PARENT,RETURN_HASH)
                with self.assertRaises(ValueError):
                    paired_job(*args)
        effects = {(a,b):c for a,b,c in contrasts(policies,RETURN_PAIRS)}
        self.assertEqual(effects['frames_vs_whole','fixed3_minus_native'],
                         dict(frames_fixed3=1,whole_fixed3=-1,frames_native=-1,whole_native=1))
        with self.assertRaises(ValueError):
            keys('keep','dense',3408,'native')

    def test_full_checkpoint_matched_route(self):
        import json
        from tools.erp_tiny.prepare import DEFAULT, select
        from tools.erp_tiny.view_series import RETURN_EXTRA, RETURN_ARMS, return_effects
        plan = select(json.loads((DEFAULT.parent/'return_budget.json').read_bytes()))
        jobs = {j['id']:j for j in plan}
        for tag, arm in RETURN_ARMS.items():
            for seed in (3407,3408,3409):
                for policy,profile in RETURN_EXTRA.items():
                    train,key = keys(tag,arm,seed,policy)
                    self.assertEqual(jobs[train]['config'],arm)
                    self.assertEqual((jobs[key]['source'],jobs[key]['seed'],jobs[key]['profile']),
                                     (train,seed,profile))
                    self.assertIn(train+'_check',jobs)
        terms = {(a,b):c for a,b,c in return_effects()}
        self.assertEqual(len(terms),12)
        self.assertEqual(terms['frames_deployment','budget_minus_band45'],
                         {'frames_budget':1,'frames_band45':-1})

    def test_budget_is_matched_to_each_arm_and_seed(self):
        for tag, arm in (('c','control'),('d','dense'),('r','dense_recover')):
            for suffix, seed in (('',3407),('_3408',3408),('_3409',3409)):
                self.assertEqual(keys(tag,arm,seed,'budget'),
                                 ('t_'+arm+suffix,'y_'+tag+'_budget'+suffix))
        effects = {(a,b):c for a,b,c in extra_effects('cdr',budget=True)}
        self.assertEqual(effects['d_deployment','budget_minus_band_joint'],
                         {'d_budget':1,'d_band_joint':-1})
        self.assertEqual(effects['r_deployment','budget_minus_band45'],
                         {'r_budget':1,'r_band45':-1})
        default = list(extra_effects('cdr'))
        self.assertEqual(len(effects)-len(default),18)

    def test_prior_matches_each_uncalibrated_budget(self):
        for tag,arm in (('c','control'),('d','dense'),('r','dense_recover')):
            for seed,suffix in ((3407,''),(3408,'_3408'),(3409,'_3409')):
                source,test = keys(tag,arm,seed,'prior')
                self.assertEqual((source,test),('t_'+arm+suffix,'p_'+tag+'_budget'+suffix))
                self.assertEqual(keys(tag,arm,seed,'budget'),(source,'y'+test[1:]))
        effects = {(a,b):c for a,b,c in extra_effects('cdr',budget=True,prior=True)}
        self.assertEqual(effects['c_deployment','prior_minus_budget'],
                         dict(c_prior=1,c_budget=-1))

    def test_small_bag_pairs_and_shift_control(self):
        self.assertEqual(keys('tight','dense_bag_tight',3407,'vote'),('t_bag_tight','i_bag_tight'))
        self.assertEqual(keys('shift','dense_bag_shift',3408,'native'),
                         ('t_bag_shift_3408','t_bag_shift_3408'))
        effects = {(a,b):c for a,b,c in contrasts({'vote':'combo_multi_vote'},BAG_PAIRS)}
        self.assertEqual(effects['tight_vs_shift','vote_minus_native'],
                         {'tight_vote':1,'shift_vote':-1,'tight_native':-1,'shift_native':1})
        with self.assertRaises(ValueError):
            keys('shift','dense_bag_shift',3409,'scene')

    def test_crossed_target_and_window_effects(self):
        from tools.erp_tiny.view_series import crop_effects
        terms = {(label,policy):coeff for label,policy,coeff in crop_effects()}
        self.assertEqual(len(terms),33)
        self.assertTrue(all(sum(row.values())==0 for row in terms.values()))
        self.assertEqual(terms['targets_by_windows','fixed3'],
                         dict(df_fixed3=1,t_fixed3=-1,w_fixed3=-1,f_fixed3=1))
        for policy in ('native','fixed3','fixed3_minus_native'):
            a,b,c = [terms[label,policy] for label in (
                'density_by_crop','target_by_crop','windows_given_dense_targets')]
            for k in set(a)|set(b)|set(c):
                self.assertEqual(a.get(k,0),b.get(k,0)+c.get(k,0))
        self.assertEqual(keys('df','dense_focus',3407,'fixed3'),
                         ('t_dense_focus','w_dense_ref_fixed3'))
        self.assertEqual(keys('df','dense_focus',3408,'fixed3'),
                         ('t_dense_focus_3408','i_df_fixed3_3408'))
