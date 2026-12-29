"""Check that edited experiment plans keep dependencies and explicit warm starts."""
import json
import unittest

from tools.erp_tiny.prepare import DEFAULT, select


class Recipes(unittest.TestCase):
    def setUp(self):
        self.jobs = {j['id']: j for j in json.loads(DEFAULT.read_bytes())['queue']}

    def test_individual_followup_recipes(self):
        for stem in ('repeat','latitude','combined','votes','selected','fresh','scene','projection','stability','mild','base_views','micro','quality','endpoints','warm_views','return_full','small_bags','long_micro','long_focus','repeat_views','fixed3','calibrated','horizon',
                     'detail_transfer','weighted_rois','fixed3_seeds','nested','source_views','bag_seeds','nested_seeds','crop_sources','budget_views','return_seeds','prior_views','return_budget','return_bags','selection_views'):
            recipe=json.loads((DEFAULT.parent/(stem+'.json')).read_bytes())
            for job in recipe['queue']:
                with self.subTest(recipe=stem, job=job['id']):
                    queue=select(recipe,keys=[job['id']])
                    self.assertEqual(queue[-1],job)
                    self.assertEqual(len(queue),len({v['id'] for v in queue}))
                    if stem in ('nested','nested_seeds','source_views','horizon','budget_views','prior_views','return_budget') and (
                            job['profile'].startswith(('combo_nested_','combo_source_','combo_blur_'))
                            or job['profile'] in ('combo_band30','combo_thin30','combo_band45')):
                        parent={'last':'n90','t_control':'i_control'}.get(job['source'],job['source']+'_check')
                        self.assertIn(parent, [v['id'] for v in queue[:-1]])
                    if job['profile'].startswith('combo_nested_prior_'):
                        from tools.erp_tiny.student_prior import parent_key
                        target=parent_key(job,queue)
                        self.assertIn(target,[j['id'] for j in queue[:-1]])
                        reseeded=select(recipe,keys=[job['id']],seed=9901)
                        self.assertEqual(parent_key(reseeded[-1],reseeded),target)
                        for item in reseeded:
                            if item['config']!='teacher':
                                self.assertEqual(item['seed'],9901)
                    if job['id']=='i_r_ctx':
                        self.assertEqual([v['id'] for v in queue],['teacher','t_dense_recover','i_r_ctx'])
                    if stem=='fresh' and job['config']=='teacher':
                        self.assertEqual([v['id'] for v in queue],['teacher'])
                    elif stem=='fresh' and job['action']=='infer':
                        self.assertEqual(len(queue),3)
                        self.assertEqual(queue[0]['config'],'teacher')
                        self.assertEqual(queue[1]['id'],job['source'])
                        self.assertEqual(queue[1]['source'],'soco')
                        self.assertEqual(queue[1]['steps'],90000)
                    if stem=='scene' and job['id']=='f_dense_focus_scene':
                        self.assertEqual([v['id'] for v in queue],
                                         ['teacher','f_dense_focus','f_dense_focus_scene'])
                    if stem=='mild' and job['id']=='l_mild_dense_3409':
                        self.assertEqual([v['id'] for v in queue],['teacher','t_dense_3409','l_mild_dense_3409'])
                        self.assertEqual([v['seed'] for v in queue[1:]],[3409,3409])
                    if stem=='mild' and job['id']=='l_train_dense_mild':
                        self.assertEqual([v['id'] for v in queue],['teacher','t_dense_mild','l_train_dense_mild'])
                    if stem=='stability' and job['id']=='f_dense_overlap':
                        self.assertEqual([v['id'] for v in queue], ['teacher','f_dense','f_dense_overlap'])
                    if stem=='micro' and job['id']=='t_micro_focus':
                        self.assertEqual([v['id'] for v in queue],['teacher','micro','t_micro_focus'])
                    if stem=='selected':
                        self.assertEqual(job['source'],'best')
                    if stem=='votes':
                        self.assertEqual(job['source'],'last')

    def test_dense_fresh_then_test(self):
        teacher = self.jobs['teacher']
        train = dict(self.jobs['t_dense'], id='long_run', config='fresh_dense',
                     source='soco', steps=90000, minutes=650)
        infer = dict(self.jobs['n90'], id='test_long', source='long_run')
        plan = dict(queue=[self.jobs['n90'], teacher, train, infer])
        result = select(plan, keys=['test_long'], seed=3409)
        self.assertEqual([j['id'] for j in result], ['teacher','long_run','test_long'])
        self.assertEqual([j['seed'] for j in result], [teacher['seed'], 3409, 3409])
        self.assertEqual(train['seed'], 3407)

    def test_refuse_misleading_checkpoint(self):
        for j in [dict(self.jobs['t_control'], config='fresh_control', steps=90000),
                  dict(self.jobs['t_control'], source='soco'),
                  dict(self.jobs['t_dense'], source='soco', config='fresh_dense')]:
            with self.subTest(job=j), self.assertRaises(ValueError):
                select(dict(queue=[self.jobs['teacher'], j]))

    def test_refuse_missing_or_wrong_order(self):
        with self.assertRaises(ValueError):
            select(dict(queue=[self.jobs['t_dense']]))
        with self.assertRaises(ValueError):
            select(dict(queue=[self.jobs['t_dense'], self.jobs['teacher']]))
        test = dict(self.jobs['n90'], source='missing')
        with self.assertRaises(ValueError):
            select(dict(queue=[test]))


if __name__ == '__main__':
    unittest.main()
