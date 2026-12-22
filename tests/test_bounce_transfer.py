from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_transfer import confidence, transfer


def learner(prior=None,part="fresh"):
    motor = SimpleNamespace(n=0,recent=[],stride=np.full(5,.08),
                            gram=np.tile(np.eye(8)*.1,(8,1,1)),rhs=np.zeros((8,8)),
                            coefficient=lambda h:np.zeros(6))
    player = SimpleNamespace(model=motor)
    fit = Competitive(player,transfer(prior,part))
    confidence(fit,prior,part)
    return fit


def test_fit_and_confidence_cross_independently():
    first = learner()
    q = np.zeros(5)
    for i in range(12):
        first.observe(2*i,q,q)
        q += .005
        first.acknowledge(q)
    memory = first.export()
    memory.evidence[:] = 4.
    fit = learner(memory,"fit")
    evidence = learner(memory,"confidence")
    full = learner(memory,"carry")
    baseline = learner(memory,"fresh")
    for x in (fit,evidence,full,baseline):
        assert x.tick is None and not x.history
    assert fit.model.n==full.model.n==memory.updates>0
    assert evidence.model.n==baseline.model.n==0
    assert np.all(evidence.weights()>0)
    assert not fit.weights().any()
    for field in ("gram","rhs"):
        np.testing.assert_array_equal(getattr(fit.model,field),getattr(full.model,field))
        np.testing.assert_array_equal(getattr(evidence.model,field),getattr(baseline.model,field))
    np.testing.assert_array_equal(evidence.weights(),full.weights())
    np.testing.assert_array_equal(fit.count,baseline.count)
    fit.model.rhs.fill(0)
    evidence.evidence.fill(0)
    assert memory.rhs.any() and memory.evidence[0]==4.


def test_cannot_change_confidence_with_pending_history():
    fit = learner()
    memory = fit.export()
    fit.observe(0,np.zeros(5),np.zeros(5))
    fit.acknowledge(np.ones(5)*.005)
    with pytest.raises(ValueError):
        confidence(fit,memory,"confidence")
    with pytest.raises(ValueError):
        transfer(memory,"other")


def test_displaced_readout_writes_new_evidence_at_the_real_horizon():
    from scripts.bouncing.transfer_score import Trace, finish
    original = learner().export()
    original.evidence[:] = [1.,2.,3.,4.]
    original.count[:] = [10,20,30,40]
    restored = learner(original,"confidence")
    for v in (restored.count,restored.evidence):
        v[:] = np.roll(v,2)
    trace = Trace(restored)
    restored.evidence[0] += .25
    restored.count[0] += 1
    actual = finish(trace,"displaced",original)
    np.testing.assert_array_equal(actual.evidence,[1.25,2.,3.,4.])
    np.testing.assert_array_equal(actual.count,[11,20,30,40])
    np.testing.assert_array_equal(original.count,[10,20,30,40])


def test_replay_report_excludes_transferred_score_from_new_evidence():
    from scripts.bouncing.motor_report import Report
    motor = learner()
    motor.evidence.fill(5.)
    trial = SimpleNamespace(drop=SimpleNamespace(learner=motor))
    report = Report()
    report(trial)
    motor.observe(0,np.zeros(5),np.zeros(5))
    motor.acknowledge(np.ones(5)*.01)
    motor.observe(2,np.zeros(5),np.ones(5)*.01)
    report(trial)
    assert report.summary()["33-233ms"]["after_hold"]=={"n":1,"advantage":0.}
