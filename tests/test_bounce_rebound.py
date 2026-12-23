"""Subsequent stroke recovery uses real observations in host time."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_rebound import Rebound, returning
from scripts.continual.bounce_trim import ResetFlight, anticipate


def mark(t,z):
    return dict(stamp=t,sampled=t,point=None if z is None else [0.,0.,z])


def controller(cls=Rebound,*args):
    window = SimpleNamespace(measured=np.zeros(3),vertical=np.array([-.25,-.30,-.20]))
    follow = SimpleNamespace(seen=True,samples=[])
    now = [0.]
    state = cls(window,follow,np.zeros(3),lambda:now[0],*args)
    def step(t,z,height=0.):
        now[0] = t
        window.measured[0] = np.degrees(-height/.25)
        follow.samples.append(mark(t,z))
        return state(np.array([.2,-.1,-.2,-.3,.4]),np.zeros(5),np.full(5,.05),0.)
    return state,step


def test_after_rise_then_descent_only_and_no_timer_refresh():
    state,step = controller()
    original = step(0.,.11)
    step(.033,.08,.007)
    step(.066,.05,.014)
    assert state.peak==pytest.approx(.014/.066)
    for t,z in [(.11,.02),(.15,.06),(.19,.09)]:
        np.testing.assert_array_equal(step(t,z),original)
    # Expected crossing is still in the future.
    np.testing.assert_array_equal(step(.23,.075),original)
    assert .23<state.cross<.30
    new = step(.30,.015)
    np.testing.assert_allclose(new,original*[1.,.15,.15,.15,1.])
    assert state.when==[300]
    assert not state.ready
    old = state.cross
    np.testing.assert_array_equal(step(.40,None),original)
    assert old==state.cross


@pytest.mark.parametrize("times,heights",[
    ([.033,.066],[.003,.006]),([.033,.066],[.022,0.]),([.088,.12],[.01,.02])])
def test_preserve_lift_for_low_speed_or_unresolved_motion(times,heights):
    state,step = controller()
    baseline = step(0.,.12)
    for t,h in zip(times,heights):
        step(t,.09,h)
    for t,z in [(.15,.025),(.19,.08),(.23,.055),(.27,.02),(.31,None)]:
        np.testing.assert_array_equal(step(t,z,heights[-1]),baseline)
    assert not state.when and state.peak<=.10


def test_fraction_uses_current_feedback_and_active_pose():
    state,step = controller()
    step(0.,.19)
    step(.033,.14,.14*.033)
    step(.066,.09,.14*.066)
    assert state.fraction(0.)==pytest.approx(.425)
    assert state.fraction(1.)==pytest.approx(.425)
    assert not state.when
    assert anticipate(state.window,None,"observed")==pytest.approx(state.window.measured[0])
    prior,_ = controller(ResetFlight,"proven")
    assert prior.fraction(0.)==0 and prior.fraction(.01)==.85


def test_returns_require_recent_downward_pair():
    center = np.zeros(3)
    a = mark(.31,.11)
    b = mark(.35,.073)
    assert returning([a,b],center,.36) is not None
    for rows,now in [([a],.32),([a,b],.34),([a,b],.46),([a,mark(.35,.13)],.36),
                     ([a,mark(.35,None)],.36),([a,mark(.45,.025)],.46)]:
        assert returning(rows,center,now) is None
