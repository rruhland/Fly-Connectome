from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_ascent import Recent, upswing
from scripts.continual.bounce_gain import Gain


def mark(y,*,wrist=False,x=300,r=20):
    ball = [x,y,r]
    return [None,None,ball] if wrist else [None,ball,None]


@pytest.mark.parametrize("wrist",[True,False])
def test_pair_uses_one_stream_and_one_clock(wrist):
    def seen(start=.03,t=.15,y=270,x=310,r=20,now=.20):
        times = [[s,s+.01] if wrist else dict(stamp=s) for s in (.10,t)]
        marks = [mark(300,wrist=wrist),mark(y,wrist=wrist,x=x,r=r)]
        return upswing(marks,times,now,start,wrist)
    assert seen()
    assert not seen(start=.12)
    assert not seen(now=.29)
    assert not seen(t=.10)
    assert not seen(t=.21,now=.23)
    assert not seen(y=310)
    assert not seen(y=298)
    assert not seen(y=100)
    assert not seen(x=340)
    assert not seen(r=35)
    assert not upswing([mark(300),mark(270)],[],.20,.03,wrist)


def test_wrist_exposure_cannot_count_twice_or_arrive_from_future():
    marks = [mark(y,wrist=True) for y in (300,280,280)]
    times = [[.10,.11],[.15,.17],[.15,.17]]
    assert not upswing(marks,times,.16,.02,True)
    assert upswing(marks,times,.18,.02,True)
    assert not upswing(marks[1:],times[1:],.18,.02,True)
    assert not upswing(marks,[None,*times[1:]],.18,.02,True)


def test_brief_rise_just_before_lift_window_expires_normally():
    # Rounded table positions around the quick reversal on the old desk.
    samples = [dict(stamp=t/1000) for t in (55,86,118,150)]
    marks = [mark(y,x=x,r=27) for x,y in [(438,356),(453,324),(467,307),(480,298)]]
    assert not upswing(marks,samples,.2,0.,False)
    assert upswing(marks,samples,.2,0.,False,previous=True)
    assert not upswing(marks,samples,.22,0.,False,previous=True)
    assert not upswing(marks,samples,.2,.10,False,previous=True)


def test_new_cue_only_reuses_accepted_steps_in_existing_window():
    window = SimpleNamespace(measured=np.zeros(3),vertical=np.zeros(3))
    follow = SimpleNamespace(seen=False,samples=[])
    now = 0.
    marks = []
    policy = Recent(window,follow,np.zeros(3),lambda:now,marks,[])
    stride = np.full(5,.06)
    initial = np.array([.1,-.5,-.4,-.2,.1])
    issued = np.array([0.,-.25,0.,-.15,0.])*stride
    unchanged = np.array([.1,.1,.1,-.02,.1])
    policy(initial,np.zeros(5),stride,0.)
    now = .033
    policy(initial,issued,stride,0.)
    for now,y in [(.10,270),(.14,250),(.175,230)]:
        follow.samples.append(dict(stamp=now,point=None))
        marks.append(mark(y))
        np.testing.assert_array_equal(policy(unchanged,issued,stride,0.),unchanged)
    now = .20
    np.testing.assert_allclose(policy(unchanged,issued,stride,0.),[.1,-.25,.1,-.15,.1])
    assert not follow.seen and policy.supplemental()==[200]
    assert all(s["point"] is None for s in follow.samples)
    now = .36
    np.testing.assert_array_equal(policy(unchanged,issued,stride,0.),unchanged)
    follow.seen = True
    now = .40
    assert policy(unchanged,issued,stride,0.)[1]==pytest.approx(-.25)
    assert policy.supplemental()==[200] and policy.reused==[200,400]
    now = .45
    np.testing.assert_array_equal(policy(unchanged,issued,stride,0.),unchanged)


def test_pitch_experiment_distinguishes_isolated_spike_and_sustained_motion():
    def estimate(readings):
        window = SimpleNamespace()
        gain = Gain(window,SimpleNamespace(),np.zeros(3),lambda:0.,"raised")
        for i,q in enumerate(readings):
            window.measured = np.array([0.,0.,q])
            gain.estimate(i/30)
        return gain.response
    assert estimate([0.,0.,-1.,0.])==0.
    assert estimate([0.,-.5,-1.,-1.5])==1.
