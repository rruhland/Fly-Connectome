"""Causal and coverage checks with synthetic data only."""
import numpy as np
import pytest
from scripts.continual import surface_memory40 as method, surface_memory40_check as study


def bank():
    v = np.arange(4.,10.,.1)
    return method.Curves([np.stack([v/3., v, v/4., r*v, v*10], axis=1)
                          for r in (.65, .70, .75)])


def test_no_effect_before_observation():
    a,b = method.Learner(bank()), method.Learner(bank())
    for i in range(9):
        np.testing.assert_array_equal(a.read(2., 5.)[0], b.read(2., 5.)[0])
    assert a.n == 0
    a.observe(2., 5., 2.5)
    prior = b.read(2., 5.)[0]
    updated = a.read(2., 5.)[0]
    assert updated[0] < prior[0] and updated[1] < prior[1]
    np.testing.assert_array_equal(prior[5:7], updated[5:7])
    assert b.n == 0 and a.n == 1


def test_recovery():
    x = method.Recall(.03, .05)
    for v in [-.2, .12, -.2]:
        for _ in range(8):
            x.observe(v)
        assert abs(x.read()-v)<.025
        assert x.active.sum() == pytest.approx(1.)
    assert x.counts.sum() == pytest.approx(12+24)


def test_partition():
    counts = {1: 55, 2: 64}
    v = list(study.order(1,2,counts))
    assert [(i,k) for a,i,k in v if a==1] == [(i,i%16) for i in range(55)]
    assert len(v)==55+36
    with pytest.raises(ValueError):
        list(study.order(1,2,{1: 70,2: 3}))


def test_input_contract():
    a = method.Learner(bank())
    with pytest.raises(ValueError):
        a.read(2.,0.)
    with pytest.raises(ValueError):
        a.observe(2.,5.,np.nan)
    assert a.n==0
    with pytest.raises(ValueError):
        method.Recall(.01, 0.)


def test_spinning_instrument_does_not_affect_public_model():
    x = bank()
    before = method.Learner(x).read(1.,5.)[0]
    x.diagnostic[:] = np.nan
    np.testing.assert_array_equal(method.Learner(x).read(1.,5.)[0],before)
