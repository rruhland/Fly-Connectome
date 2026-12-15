import numpy as np
from scripts.continual.signed_gap import observe,measure
from scripts.continual.signed_gap_score import report


class Blade:
    def pose(self,q):
        return np.tile([0,0,0,0,1,0],(len(q),1))


def test_gap_does_not_bridge_missing_images():
    x = np.array([[0,.10,.01],[0,-.10,.01]])
    args = x,np.zeros((2,5)),Blade(),np.zeros(3)
    assert observe(np.array([0,1]),*args)[4]==1
    assert observe(np.array([0,2]),*args)[4]==0
    assert np.isnan(measure([dict(x=None)],Blade(),np.zeros(3))).all()


def test_sparse_coverage_below_blade():
    r = report()
    assert r['passed']
    assert sum(p['missed']['n'] for p in r['panels'])==67
    assert not any(p['options']['below']['stable'][-1] for p in r['panels'])
