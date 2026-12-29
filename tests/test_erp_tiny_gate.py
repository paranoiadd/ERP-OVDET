"""Regression tests for the live-card gates. No GPU or server needed."""
import unittest

from tools.erp_tiny.gate import Ownership, UUIDS, validate_job, evidence_limit


def devices(free=(), own=()):
    return {i:{'uuid':u,'state':'free' if i in free else 'own' if i in own else 'other'}
            for i,u in enumerate(UUIDS)}


class Cooldown(unittest.TestCase):
    def setUp(self):
        self.gate=Ownership()

    def test_starting_free_and_other_release(self):
        for sec in range(0,65,5):
            self.assertEqual(self.gate.observe(devices([3]),sec),[3] if sec==60 else [])
        self.assertEqual(self.gate.observe(devices(),61),[])
        for sec in range(62,122):
            self.assertEqual(self.gate.observe(devices([3]),sec),[])
        self.assertEqual(self.gate.observe(devices([3]),122),[3])

    def test_gap_and_uuid_reset_timer(self):
        for t in range(60):
            self.gate.observe(devices([0]),t)
        self.assertEqual(self.gate.observe(devices([0]),91),[])
        for t in range(92,151):
            self.gate.observe(devices([0]),t)
        data=devices([0])
        data[0]['uuid']=UUIDS[1]
        self.assertEqual(self.gate.observe(data,151),[])
        self.assertEqual(self.gate.observe(devices([0]),152),[])

    def test_own_handoff_and_competitor(self):
        for sec in range(0,100,5):
            self.assertEqual(self.gate.observe(devices([3],[1]),sec,(1,'ours')),[])
        self.assertEqual(self.gate.observe(devices([1,3]),101,None,(1,'ours')),[1,3])
        self.assertEqual(self.gate.observe(devices([3]),102,None,(1,'ours')),[3])
        self.assertEqual(self.gate.observe(devices([1,3]),103,None,(1,'ours')),[3])

    def test_other_task_during_training_forces_cooldown(self):
        self.gate.observe(devices(own=[2]),0,(2,'train'))
        self.gate.observe(devices(),1,(2,'train'))
        self.gate.observe(devices(own=[2]),2,(2,'train'))
        self.assertEqual(self.gate.observe(devices([2]),3,None,(2,'train')),[])

    def test_foreign_process_leaves_during_our_job(self):
        self.gate.observe(devices(own=[3]),0,(3,'train'))
        self.gate.observe(devices(),1,(3,'train'))
        for t in range(2,64,5):
            self.gate.observe(devices(own=[3]),t,(3,'train'))
        self.assertEqual(self.gate.observe(devices([3]),63,None,(3,'train')),[3])

    def test_long_gap_before_exit_cancels_handoff(self):
        self.gate.observe(devices(own=[3]),0,(3,'train'))
        self.assertEqual(self.gate.observe(devices([3]),40,None,(3,'train')),[])

    def test_remote_reconnect_requires_a_full_minute(self):
        self.gate.note_job(3,'train',resumed=True)
        for t in range(0,60,5):
            self.gate.observe(devices(own=[3]),t,(3,'train'))
        self.assertEqual(self.gate.observe(devices([3]),59,None,(3,'train')),[])

    def test_new_competitor_or_missed_sample_restarts_exclusive_timer(self):
        for cause in ['other','gap','unknown']:
            gate=Ownership()
            gate.note_job(3,'train',resumed=True)
            for t in range(0,60,5):
                gate.observe(devices(own=[3]),t,(3,'train'))
            if cause=='other':
                gate.observe(devices(),58,(3,'train'))
            elif cause=='unknown':
                gate.observe({},58,(3,'train'))
            gate.observe(devices(own=[3]),70,(3,'train'))
            self.assertEqual(gate.observe(devices([3]),71,None,(3,'train')),[])

    def test_no_own_credit_for_unknown_token(self):
        self.gate.observe(devices(own=[3]),0)
        self.assertEqual(self.gate.observe(devices([3]),1,None,(3,'previous')),[])

    def test_large_archive_only_for_nested_probe(self):
        job = dict(action='infer',profile='combo_nested_budget_band_joint',save='view_stages')
        name = 'view_stages.npz'
        self.assertGreater(evidence_limit(job,name),3402*3100*6*4 + 1024**2)
        self.assertEqual(evidence_limit(job),390 << 20)
        for other in ('nested/'+name,'windows.npz','console.log'):
            self.assertEqual(evidence_limit(job,other),95 << 20)
        for change in (dict(action='train'),dict(profile='native'),dict(save=None)):
            other = {**job,**change}
            self.assertEqual(evidence_limit(other,name),95 << 20)
            self.assertEqual(evidence_limit(other),145 << 20)

    def test_refuse_bad_names_and_actions(self):
        for data in [dict(id='../bad'),dict(id='ok',action='exec')]:
            with self.assertRaises(ValueError):
                validate_job(data)


if __name__=='__main__':
    unittest.main()
