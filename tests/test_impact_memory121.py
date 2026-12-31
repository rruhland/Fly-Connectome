import numpy as np
import pytest

from scripts.continual import impact_memory121 as policy


def active(trace,change,fresh=True,t=.08):
    return trace.evolve(fresh,change,t,[0.,0.,0.])


def test_no_free_excitation():
    t=policy.Traces()
    for i in range(20):
        assert not any(active(t,5.,False,i/30.))
    assert t.past is None


def test_passive_fall_and_a_reversal_are_different():
    a,b=policy.Traces(),policy.Traces()
    for trace in (a,b):
        assert not any(active(trace,-1.2,True,0.))
    assert any(active(a,.8,True,.04))
    assert not any(active(b,-1.6,True,.04))


def test_past_motion_survives_without_new_frames_then_decays():
    trace=policy.Traces()
    active(trace,1.)
    prev=trace.state[0]
    active(trace,2.,False,.12)
    np.testing.assert_allclose(trace.state[0],policy.POLES[0]*prev)
    assert 0.<abs(trace.state[0])<abs(prev)
    assert trace.past==(1.,.08)


def test_only_body_trace_on_public_motion_if_missing():
    trace=policy.Traces()
    z=trace.evolve(False,3.,.1,[4.,6.,8.])
    assert not any(z[:6]) and any(z[6:])


def test_frozen_vs_carried_and_reset():
    w=np.ones(48)
    for key in policy.MODES:
        a=policy.Skill(w,key,w)
        motor=a.start()
        assert not any(a.save())
        for i in range(11):
            motor.read(.04,1.,.001*i,i/30.,True,[0.]*3,[6.]*3,[0.]*3,[0.]*3)
        assert (a.save()[-1]>0)==(key in ("carry","reverse"))
        assert not any(a.start().traces.state)


def test_no_corrupt_or_missing_weights():
    with pytest.raises(ValueError):
        policy.Skill(np.zeros(47),"carry",np.zeros(48))
    with pytest.raises(ValueError):
        policy.Skill([np.inf]*48,"carry",np.zeros(48))
