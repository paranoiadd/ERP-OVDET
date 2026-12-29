import unittest
from unittest.mock import patch
from pathlib import Path

from tools.erp_tiny import review, verify_runs


class LiveReview(unittest.TestCase):
    def test_newly_collected_archive_is_deferred_by_snapshot(self):
        with patch.object(verify_runs,'read',return_value={'queue':[{'id':'arriving'}]}), \
                patch.object(verify_runs,'save'),patch.object(verify_runs,'verify') as inspect, \
                patch.object(Path,'exists',return_value=True),patch.object(Path,'glob',return_value=[]):
            result = verify_runs.reconcile(Path('unused'),available=set())
            self.assertEqual(result['pending'],['arriving'])
            self.assertEqual(result['validated'],0)
            inspect.assert_not_called()

    def test_reversed_queue_is_scored_when_control_arrives(self):
        scope = Path('records')
        ledger = dict(queue=[{'id':'candidate'},{'id':'later'}])
        spec = {'comparisons':{'candidate':['later']}}
        with patch.object(review,'read',return_value=ledger),patch.object(Path,'is_file',lambda p:'candidate' in p.parts), \
             patch.object(review.paired,'compare') as estimate:
            review.comparisons(scope,spec,'candidate',False)
            estimate.assert_not_called()
            with self.assertRaisesRegex(ValueError,'missing inputs'):
                review.comparisons(scope,spec,None,True)
        with patch.object(review,'read',return_value=ledger),patch.object(Path,'is_file',return_value=True), \
             patch.object(review,'verified',side_effect=[False,True]),patch.object(review.paired,'compare') as estimate:
            review.comparisons(scope,spec,'later',False)
            estimate.assert_called_once_with(scope,'later',['candidate'],'scene',2000)

    def test_full_audit_does_not_accept_truncation(self):
        with self.assertRaisesRegex(ValueError,'full reconciliation'):
            verify_runs.reconcile(Path('unused'),complete=True,available={'older'})
