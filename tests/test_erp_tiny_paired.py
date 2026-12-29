import unittest

import numpy as np

from tools.erp_tiny.paired import weighted_ap


def expanded(truth,owners,hits,scores,weights):
    """Independent implementation that repeats complete images before stable sorting."""
    result=[]
    owner=np.asarray(owners)
    for draw in weights:
        total=draw@truth
        if total==0:
            result.append(np.nan)
            continue
        order=[]
        for i,n in enumerate(draw):
            order.extend(list(np.flatnonzero(owner==i))*int(n))
        order.sort(key=lambda j:-scores[j])
        cum=np.cumsum(np.asarray(hits)[order])
        precision=cum/np.arange(1,len(cum)+1)
        vals=[np.max(precision[cum/total>=cut],initial=0.) for cut in np.linspace(0.,1.,101)]
        result.append(100*np.mean(vals))
    return np.asarray(result)


class TestPaired(unittest.TestCase):
    def test_repetition_with_tied_and_untied_scores(self):
        rng=np.random.default_rng(131)
        for tied in [False,True]:
            n=14
            owner=rng.integers(n,size=110)
            hit=rng.random(110)<.22
            scores=np.round(rng.random(len(hit)),0 if tied else 7)
            order=np.lexsort((owner,-scores))
            owner,hit,scores=(x[order] for x in (owner,hit,scores))
            positives=np.bincount(owner[hit],minlength=n)+rng.integers(2,size=n)
            draws=rng.multinomial(n,np.full(n,1/n),size=12).astype(np.int32)
            draws[0]=0
            draws[1]=1
            draws[2]=np.arange(n)%3
            np.testing.assert_allclose(weighted_ap(positives,owner,hit,scores,draws),
                                       expanded(positives,owner,hit,scores,draws),atol=1e-8,equal_nan=True)

    def test_no_predictions_is_zero_only_with_support(self):
        values=weighted_ap(np.array([0,1]),np.zeros(0,int),np.zeros(0,bool),np.zeros(0,float),
                           np.array([[1,0],[0,1]]))
        self.assertTrue(np.isnan(values[0]))
        self.assertEqual(values[1],0)


if __name__=='__main__':
    unittest.main()
