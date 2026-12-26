import json
import numpy as np
import pytest

from scripts.continual import command_overlap, travel_memory, travel_practice, strike_phase
from scripts.continual import surface_motor_score as surface, surface_feedback


def test_previous_commands_only_and_no_evidence_inside_span():
    arm = travel_memory.Travel()
    for x in range(16):
        assert arm.tick(x,2*x)==.5
    assert arm.tick(38,15)==.5
    np.testing.assert_array_equal(arm.taps[:,0],[38,29])
    with pytest.raises(ValueError):
        arm.tick(1.,np.nan)
    with pytest.raises(ValueError):
        travel_memory.Travel(span=-1.)


@pytest.mark.parametrize('limited',[False,True])
@pytest.mark.parametrize('regular',[True,False])
def test_recover_distinct_motion_and_keep_history(limited,regular):
    arm = travel_memory.Travel()
    kernel = arm.weight[0].copy()
    if regular:
        u = np.tile(np.r_[0:32:8,32:-32:-8,-32:0:8],5)
    else:
        rng = np.random.default_rng(1364)
        u = [0]
        for step in rng.choice([-8,8],200):
            u.append(np.clip(u[-1]+step,-32,32))
        u = np.array(u)
    clipped = command_overlap.saturate(np.tile(u[:,None],(1,3)),(-16,16))[:,0]
    q = np.r_[0,np.convolve(clipped if limited else u,kernel)]
    for x,y in zip(u,q[:len(u)],strict=True):
        arm.tick(x,y)
    assert abs(arm.probability-int(limited))<(.1 if regular else .01)
    before = arm.weight.copy(),arm.taps.copy(),arm.P.copy()
    confidence = abs(arm.probability-.5)
    arm.soften()
    assert 0<abs(arm.probability-.5)<confidence
    for a,b in zip((arm.weight,arm.taps,arm.P/2),before,strict=True):
        np.testing.assert_array_equal(a,b)


def test_simulated_lag_only_changes_absolute_shoulder():
    rng = np.random.default_rng(1365)
    u = rng.integers(-34,35,(5,50,5))
    origin = -11.
    limited = travel_practice.internal(u,origin)
    for x,y in zip(u,limited,strict=True):
        relative = x[:,1:4]-origin
        expected = command_overlap.saturate(relative,(-16,16))[:,0]+origin
        np.testing.assert_array_equal(y[:,1],expected)
        np.testing.assert_array_equal(y[:,[0,2,3,4]],x[:,[0,2,3,4]])
        only = travel_practice.internal(x[None],origin,direction=1)
        assert np.all(only[0,:,1]<=x[:,1])
    np.testing.assert_array_equal(travel_practice.internal(u,origin,.5),(u+limited)/2)


def test_time_edits_and_oracle_are_separate():
    for i,pair in enumerate(strike_phase.PAIRS):
        assert strike_phase.index(pair)==i
    assert len(strike_phase.PAIRS)==25
    for prior in (.55,.58,.69):
        for update in (None,.52,.71):
            a,b = [np.array(surface.select(prior,update,level)) for level in (.51,.73)]
            assert np.flatnonzero((a!=b).any(axis=0)).tolist()==[surface.MODES.index('assisted')]
            if update is not None:
                assert a[1,3]==a[1,4]==a[1,5]==int(update>=.64)
            if prior==.55:
                assert a[0,3]==a[0,4]==a[0,5]==0


def test_new_controller_has_only_one_motor_and_disjoint_training():
    p = surface_feedback.policy()
    assert p==json.loads(surface_feedback.MODEL.read_text())
    assert len(p['motor']['one'])==44 and p['motor']['one']==p['motor']['pair']
    start = surface_feedback.FIRST
    assert set(p['training']).isdisjoint(range(start,start+36))
