from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_context import MoveEvidence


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


def test_recheck_keeps_all_pairs_but_requires_new_success_to_use_them():
    first = make()
    ref = np.zeros(5)
    rng = np.random.default_rng(455)
    for i in range(60):
        first.observe(2*i,ref,ref)
        ref += rng.normal(size=5)*.01
        first.acknowledge(ref)
    saved = first.export()
    assert first.weights()[0]>.5
    restored = make(saved)
    restored.recheck()
    assert not restored.weights().any()
    np.testing.assert_array_equal(restored.coefficient(2),restored.prior[0])
    for key,value in vars(saved).items():
        np.testing.assert_array_equal(value,getattr(restored.export(),key))
    with pytest.raises(ValueError):
        restored.recheck()
    restored.observe(0,ref,ref)
    restored.acknowledge(ref+.01)
    assert restored.model.n==saved.updates
    restored.observe(2,ref+.01,ref+.01)
    assert restored.model.n==saved.updates+5
    assert 0.<restored.weights()[0]<.12
    assert not restored.weights()[1:].any()
    assert np.any(restored.coefficient(2)!=restored.prior[0])
    assert restored.count[0]==saved.count[0]+1


def test_exclude_corrupt_axis_from_fit_and_competition_but_keep_clean_pairs():
    def replay(spike):
        m = make()
        ref = np.zeros(5)
        for i in range(4):
            q = ref.copy()
            flags = np.ones(5,dtype=bool)
            if i==1:
                q[2] += spike
                flags[2] = False
            m.observe(i*2,q,ref,valid=flags)
            ref += .001
            m.acknowledge(ref)
        # The current endpoint can use the first exchange, but neither
        # the spike nor the velocity computed from that spike.
        assert m.pairs[:,2].tolist()==[False,False,True]
        assert m.model.n==25
        return m.export()
    a,b = replay(.09),replay(-.12)
    for x in ("gram","rhs","evidence","count"):
        np.testing.assert_array_equal(getattr(a,x),getattr(b,x))


def test_no_motor_evidence_from_a_wholly_unmeasured_interval():
    m = make()
    q = np.zeros(5)
    m.observe(0,q,q)
    m.acknowledge(q)
    m.observe(2,q,q,valid=np.zeros(5,dtype=bool))
    assert m.model.n==0 and not m.count.any()
    m.acknowledge(q)
    with pytest.raises(ValueError,match="Discontinuous"):
        m.observe(4,q,q+.01)


def test_group_by_previous_actual_step_per_horizon_and_invert_only_at_read():
    old = np.zeros((9,5))
    old[::2,1] = .05
    valid = np.ones(9,bool)
    valid[2] = False
    decisions = []
    for mode in ("split","swapped","short"):
        selector = MoveEvidence(2*np.arange(1,10),mode)
        selector.update(old,np.ones(9),valid)
        decisions.append([selector.weights(q)>0 for q in old[:2]])
    split,swapped,short = np.array(decisions)
    assert np.array_equal(split,swapped[::-1])
    assert np.array_equal(split[0],[1,0,0,0,1,0,1,0,0])
    assert np.array_equal(split[1],[0,1,0,1,0,1,0,0,0])
    assert np.array_equal(short[0],short[1])
    assert np.array_equal(short[1],split.any(axis=0))


def test_evidence_tracks_real_acknowledgements_on_the_original_exchange():
    learner = make()
    learner.selector = MoveEvidence(learner.horizons,"split")
    q = np.zeros(5)
    for i in range(4):
        learner.observe(i*2,q,q)
        if i==1:
            q = np.full(5,.003)
        learner.acknowledge(q)
    # Initial states had predecessor context hold, hold, move.
    np.testing.assert_array_equal(learner.selector.count,[[2,2,1,0],[1,0,0,0]])


def test_replay_report_splits_evidence_without_changing_commands():
    from scripts.bouncing.motor_report import Report
    learner = make()
    report = Report()
    trial = SimpleNamespace(drop=SimpleNamespace(learner=learner))
    q = np.zeros(5)
    for i in range(6):
        learner.observe(i*2,q,q)
        scores = learner.weights().copy()
        report(trial)
        np.testing.assert_array_equal(scores,learner.weights())
        if i%2:
            q = q+.003
        learner.acknowledge(q)
    np.testing.assert_allclose(report.groups.evidence.sum(axis=0),learner.evidence)
    np.testing.assert_array_equal(report.groups.count.sum(axis=0),learner.count)
    data = report.summary()
    assert data["33-233ms"]["after_motion"]["n"]>0
    assert data["267-400ms"]["after_hold"]["advantage"] is None
