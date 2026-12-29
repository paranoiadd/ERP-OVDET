import unittest
import numpy as np

from tools.erp_tiny.impact import changes, training_index


class InstanceChanges(unittest.TestCase):
    def test_identical_schedule_different_initialization(self):
        jobs = [dict(id=name, action='train', config='dense', source=src, seed=3407, steps=4000)
                for name,src in [('t_dense','last'),('r_whole','f_dense_focus')]]
        available = {'t_dense','r_whole'}
        index = training_index(jobs,available)
        self.assertEqual(index['last','dense',4000,3407], 't_dense')
        self.assertEqual(index['f_dense_focus','dense',4000,3407], 'r_whole')
        with self.assertRaises(ValueError):
            training_index(jobs+jobs, available)

    def test_new_and_lost_and_unchanged_targets(self):
        before = np.array([1,1,0,0,0,0,0],dtype=bool)
        after = np.array([1,0,1,1,1,0,0],dtype=bool)
        coverage = np.array([1,1,0,0,1,1,0],dtype=bool)
        proposals = np.array([1,0,0,1,0,1,0],dtype=bool)
        result = changes(before, after, coverage, proposals)
        self.assertEqual(np.where(result['gained'])[0].tolist(), [2,3,4])
        self.assertEqual(np.where(result['lost'])[0].tolist(), [1])
        self.assertEqual(np.where(result['gained_no_proposal'])[0].tolist(), [2])
        self.assertEqual(np.where(result['gained_proposal_only'])[0].tolist(), [3])
        self.assertEqual(np.where(result['gained_final_unmatched'])[0].tolist(), [4])
        self.assertEqual(np.where(result['missed_final_unmatched'])[0].tolist(), [4,5])
        self.assertEqual(np.where(result['missed_no_proposal'])[0].tolist(), [2,6])
