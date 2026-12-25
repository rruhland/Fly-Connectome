import numpy as np
from scipy.optimize import linprog
from scripts.continual import available_lift_score as study


def test_rate_box_including_unreachable_angles():
    rng = np.random.default_rng(1019)
    for _ in range(12):
        a = rng.normal(size=(12,5))
        a[0,0] = 0
        for target in (-40.,.7,40.):
            limit = study.debt.LIMIT
            mass = limit*abs(a[:,0]).sum()
            fit = linprog(-a[:,1:].mean(axis=1),A_eq=a[:,0][None,:],b_eq=[np.clip(target,-mass,mass)],
                          bounds=(-limit,limit))
            assert fit.success
            np.testing.assert_allclose(-fit.fun,study.ceiling(a,target,True),atol=1e-8)


def test_available_lift_decision():
    d = study.debt.load(study.ROOT/'results.json',set())
    assert study.decide(d)==d['checks']
    assert not d['advance']
    assert d['effects']['base']['pair']['net']==-6
