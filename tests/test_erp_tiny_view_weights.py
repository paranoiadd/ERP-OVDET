import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from tools.erp_tiny import view_weights as weights
from tools.erp_tiny.weight_replay import factorial, verify_endpoints


class ViewSelectionTest(unittest.TestCase):
    def setUp(self):
        self.a = [np.full((1,6),i,dtype=float) for i in range(3)]
        self.b = [a+10. for a in self.a]

    def test_no_unobserved_middle_on_high_definition(self):
        self.assertEqual(weights.route('abb',1920,960),'abb')
        self.assertEqual(weights.route('abb',3840,2048),'ab')
        self.assertEqual(weights.route('abb',2666,1333),'ab')
        self.assertEqual(weights.route('abb',2665,1332),'abb')
        high = weights.select_views('aba',self.a[::2],self.b[::2],3840,2048)
        self.assertIs(high[0],self.a[0])
        self.assertIs(high[1],self.a[2])
        with self.assertRaises(ValueError):
            weights.select_views('aba',self.a,self.b,3840,2048)

    def test_independent_checkpoints_and_same_native_prior(self):
        with patch.object(weights,'reconsider') as call:
            weights.detect('bab',self.a,self.b,1920,960,'boxes','scores','prior',zero_based=False)
        args = call.call_args.args
        self.assertEqual(args[0:2],(weights.PROFILE,'prior'))
        self.assertIs(args[2][0],self.b[0])
        self.assertIs(args[2][1],self.a[1])
        self.assertIs(args[2][2],self.b[2])
        self.assertEqual(call.call_args.kwargs,{'zero_based':False})
        with self.assertRaises(ValueError):
            weights.select_views('abaa',self.a,self.b,1920,960)
        self.b[2][0,1] = np.nan
        with self.assertRaises(ValueError):
            weights.select_views('abb',self.a,self.b,1920,960)

    def test_additive_and_interaction_allocations(self):
        values = {k:sum(v for v,c in zip((1.,-2.,3.),k) if c=='b') for k in weights.KEYS}
        effects = weights.contrasts(values)
        for name,x in zip(weights.VIEWS,(1.,-2.,3.)):
            self.assertAlmostEqual(effects[name]['contribution'],x)
            self.assertEqual(effects[name]['marginal'],x)
        triple = weights.contrasts({k:float(k=='bbb') for k in weights.KEYS})
        for effect in triple.values():
            self.assertAlmostEqual(effect['contribution'],1./3.)
            self.assertEqual(effect['marginal'],.25)
        with self.assertRaises(ValueError):
            weights.contrasts(dict(aaa=1.,bbb=2.))
        self.assertEqual(factorial({},['return']),[])

    def test_middle_slot_cannot_change_two_pass_digest(self):
        rows = [dict(pair='mock',choice='abb',large_sha256='same'),
                dict(pair='mock',choice='aab',large_sha256='changed')]
        with self.assertRaisesRegex(ValueError,'middle assignment'):
            # Only empty control lists are needed for the synthetic pair.
            with patch('tools.erp_tiny.weight_replay.Path.exists',return_value=False):
                verify_endpoints(Path('dummy'),rows)


if __name__=='__main__':
    unittest.main()
