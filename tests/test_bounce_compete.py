from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_compete import Competitive


def make(memory=None):
    model = SimpleNamespace(n=0,recent=[],stride=np.full(5,.08),
                            gram=np.tile(.01*np.eye(8),(8,1,1)),rhs=np.zeros((8,8)))

    def coefficient(h):
        p = np.eye(8)[[0,2,4,5,6,7]]
        p[0,1] = 1./h
        return np.linalg.solve(p@model.gram[h-1]@p.T,p@model.rhs[h-1])

    model.coefficient = coefficient
    return Competitive(SimpleNamespace(model=model),memory)


def test_evaluate_before_update_and_carry_only_completed_rows():
    learner = make()
    ref = np.zeros(5)
    rng = np.random.default_rng(423)
    for k in range(60):
        learner.observe(k*2,ref,ref)
        if k==1:
            assert learner.count[0]==1
            assert abs(learner.evidence[0])<1.e-12
        ref += rng.normal(size=5)*.01
        learner.acknowledge(ref)
    assert learner.weights()[0] > .8
    assert np.any(learner.coefficient(2))
    assert not learner.coefficient(1).any()
    prior = learner.export()
    second = make(prior)
    assert second.expected is None and second.tick is None
    np.testing.assert_allclose(second.coefficient(2),learner.coefficient(2))
    second.observe(0,ref,ref)
    assert second.model.n == prior.updates
    second.acknowledge(ref)
    second.observe(2,ref,ref)
    assert second.model.n == prior.updates+5
    assert prior.count[0]==59
    assert second.count[0]==60


def test_discontinuity_cannot_supply_credit():
    learner = make()
    ref = np.zeros(5)
    learner.observe(0,ref,ref)
    learner.acknowledge(ref)
    with pytest.raises(ValueError):
        learner.observe(2,ref,ref+.01)
    assert not learner.count.any()
    prior = learner.export()
    prior.gram[0,0,0] = np.nan
    with pytest.raises(ValueError):
        make(prior)
