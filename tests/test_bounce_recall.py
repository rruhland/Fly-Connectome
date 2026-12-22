from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_body import UNIT
from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_recall import Recall, snapshot


def motor(memory=None):
    model = SimpleNamespace(n=0,recent=[],stride=np.full(5,.08),
                            gram=np.tile(.01*np.eye(8),(8,1,1)),rhs=np.zeros((8,8)))
    def coefficient(h):
        p = np.eye(8)[[0,2,4,5,6,7]]
        p[0,1] = 1./h
        return np.linalg.solve(p@model.gram[h-1]@p.T,p@model.rhs[h-1])
    model.coefficient = coefficient
    return Competitive(SimpleNamespace(model=model),memory)


def fitted():
    memory = motor().export()
    # A known coefficient of 2 on the average displacement for h=2.
    memory.rhs[1,0] = .025
    memory.evidence[0] = 50
    memory.count[0] = 100
    memory.updates = 500
    return memory


def test_no_transfer_until_measured_and_no_credit_to_refit():
    carry,fresh = motor(fitted()),motor()
    learner = Recall(carry,fresh)
    assert carry.coefficient(2)[0]==pytest.approx(2.)
    np.testing.assert_array_equal(learner.model.coefficient(2),np.zeros(6))
    q = np.zeros(5)
    learner.observe(0,q,q)
    ref = np.full(5,UNIT*3)
    learner.acknowledge(ref)
    assert learner.export().updates==500 and learner.count.sum()==0
    # Deliberately destroy the current model. The prediction made at the
    # initial acknowledgement must still score perfectly on this outcome.
    carry.model.rhs[:] = 0.
    learner.observe(2,ref,ref)
    np.testing.assert_allclose(learner.loss[:,0],[45.,0.,45.],atol=1.e-10)
    assert learner.weights()[0]==pytest.approx(.9)
    assert learner.count.tolist()==[5,0,0,0]
    assert learner.export().updates==505 and fresh.export().updates==5
    assert learner.coefficient(2)[0]==pytest.approx(.9*carry.coefficient(2)[0])
    assert not learner.coefficient(3).any()
    learner.acknowledge(ref)
    learner.observe(4,ref,ref)
    np.testing.assert_allclose(learner.loss[:,1],[45.,45.,45.])
    errors = learner.errors()
    assert errors["motion_rms_ticks"]["pairs"]==10
    assert errors["hold_rms_ticks"]["pairs"]==5
    assert errors["rms_ticks"]==errors["short_rms_ticks"]
    for key in ("fresh","saved","blend"):
        total = 15*errors["rms_ticks"][key]**2
        split = 10*errors["motion_rms_ticks"][key]**2+5*errors["hold_rms_ticks"][key]**2
        assert total==pytest.approx(split,rel=2.e-6)
    second = Recall(motor(learner.export()),motor())
    assert not second.weights().any() and not second.pending


def test_rejected_bad_prediction_and_masked_axis():
    for direction in (-1,1):
        learner = Recall(motor(fitted()),motor())
        q = np.zeros(5)
        learner.observe(0,q,q)
        ref = np.full(5,3*UNIT)
        learner.acknowledge(ref)
        q[0] = direction*2.
        learner.observe(2,q,ref,valid=np.arange(5)>0)
        assert learner.count[0]==4
        assert not learner.weights().any()
        with pytest.raises(RuntimeError):
            learner.observe(4,q,ref)
        assert not learner.pending


def test_displace_only_the_readout_and_ignore_invalid_endpoints():
    learner = Recall(motor(fitted()),motor(),displaced=True)
    q = np.zeros(5)
    learner.observe(0,q,q)
    learner.acknowledge(q+UNIT*3)
    learner.observe(2,q+UNIT*3,q+UNIT*3)
    assert np.flatnonzero(learner.weights()).tolist()==[2]
    assert np.flatnonzero(learner.advantage).tolist()==[0]
    learner.acknowledge(q)
    before = learner.export()
    learner.observe(4,q,q,valid=np.zeros(5,bool))
    assert learner.count.sum()==5
    for k,v in vars(learner.export()).items():
        np.testing.assert_array_equal(v,getattr(before,k))


def test_snapshot_matches_individual_readouts_and_carry_is_unmodified():
    baseline = motor(fitted())
    learner = Recall(motor(fitted()),motor())
    rng = np.random.default_rng(39)
    q = np.zeros(5)
    for k in range(40):
        actual = q+rng.normal(0,.004,5)
        learner.observe(2*k,actual,q)
        baseline.observe(2*k,actual,q)
        q += rng.normal(0,.008,5)
        learner.acknowledge(q)
        baseline.acknowledge(q)
        for m in (learner.fresh,learner.carry):
            np.testing.assert_allclose(snapshot(m),[m.coefficient(h) for h in m.horizons],atol=1.e-12)
    for k,v in vars(learner.export()).items():
        np.testing.assert_array_equal(v,getattr(baseline.export(),k))
    summary = learner.summary()
    learner.reset()
    assert summary==learner.summary() and not learner.pending
    with pytest.raises(ValueError):
        Recall(baseline,baseline)
