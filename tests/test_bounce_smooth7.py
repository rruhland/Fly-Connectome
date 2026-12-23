import numpy as np
import pytest

from scripts.continual.bounce_smooth7 import Coordinated,share_lift


Z = np.zeros(3)
V = np.array([-.22,-.33,-.24])


def advance(d,now,step,offset=Z,measured=Z):
    command = d.shape(step,offset,V,[],[],58.,now,1.)
    return d.apply(command,offset,measured,V)


def test_wrist_dominated_lift_shares_load_at_first_read():
    d = Coordinated()
    first = np.radians([0.,-.44,-2.99])
    got = advance(d,1.,first)
    assert np.all(got<0.) and abs(got[1])>abs(first[1])
    assert .75*abs(first[2])<=abs(got[2])<abs(first[2])
    assert abs(got.sum())<=abs(first.sum())
    assert np.linalg.norm(got)<np.linalg.norm(first)
    assert got@V==pytest.approx(first@V)


def test_sharing_never_borrows_angular_or_height_budget():
    rng = np.random.default_rng(701)
    for step,vertical in zip(-rng.uniform(0,.05,size=(500,3)),
                             -rng.uniform(.01,.5,size=(500,3)),strict=True):
        out = share_lift(step,vertical)
        assert np.all(out<=0.)
        assert out.min()>=step.min()-1.e-12 and out.sum()>=step.sum()-1.e-12
        assert out@vertical<=step@vertical+1.e-12


@pytest.mark.parametrize("step",[[0.,0.,0.],[.4,.25,.1],[.18,-1.6,-.1],[-.79,-1.23,-.79]])
def test_neutral_steering_and_balanced_openings_keep_direction(step):
    command = np.radians(step)
    np.testing.assert_array_equal(advance(Coordinated(),1.,command),command)


def test_brake_uses_motion_only_on_adjacent_readings():
    # At a stationary reference the elbow is still catching up.
    follow = np.radians([.5,.5,.5])
    motion = np.radians([0.,-.5,0.])
    for dt in (.033,.132):
        d = Coordinated()
        advance(d,1.,Z)
        out = advance(d,1.+dt,follow,measured=motion)
        assert np.degrees(out[1])==pytest.approx(.17 if dt<.055 else .5)
        np.testing.assert_allclose(out[[0,2]],follow[[0,2]])


def test_reverse_from_actual_rounded_reference_then_ramp_and_stop():
    d = Coordinated()
    advance(d,1.,np.radians([-.8,-.8,-.8]))
    ref = np.radians([-.8,-.8,0.])
    oppose = np.radians([.5,.5,.5])
    changed = advance(d,1.033,oppose,ref)
    np.testing.assert_allclose(np.degrees(changed),[0.,0.,.5])
    assert d.reversals==[1.033]
    received = ref+np.radians([0.,0.,.53])
    continued = advance(d,1.066,oppose,received)
    np.testing.assert_allclose(continued,oppose)
    np.testing.assert_array_equal(advance(d,1.1,Z,received),Z)


def test_observed_budget_still_limits_issued_lift():
    d = Coordinated()
    advance(d,1.,Z)
    step = np.radians([0.,-.45,-1.75])
    # Unresolved lift exceeds the existing 24 mm pending budget.
    out = advance(d,1.033,step,np.radians([-2.,-2.,-2.]))
    np.testing.assert_array_equal(out,Z)


@pytest.mark.parametrize("wrist",[None,[310,221,22],[310,241,22]])
def test_only_fresh_two_view_turn_keeps_a_small_proposed_lift(wrist):
    rows = [dict(stamp=t,sampled=t+.020,point=[0.,0.,z])
            for t,z in [(1.2,.09),(1.25,.11),(1.30,.10)]]
    marks = [[None,[389,260,12],None],[None,[395,247,13],[309,227,22]],
             [[376,310],[399,251,12],wrist]]
    d = Coordinated()
    ref = np.radians([.35,.35,.35])
    advance(d,1.287,ref)
    step = d.shape(-ref,ref,V,rows,marks,58.,1.32,1.)
    result = np.degrees(d.apply(step,ref,Z,V))
    np.testing.assert_allclose(result,-.17 if wrist and wrist[1]==241 else 0.)
