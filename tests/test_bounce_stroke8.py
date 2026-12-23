"""Reactive 8 direct control on reduced public camera and encoder traces."""
import numpy as np
import pytest

from scripts.continual.bounce_stroke8 import Stroke8


VERTICAL = np.array([-.218,-.333,-.238])
ZERO = np.zeros(3)


def cycle(stroke,i,offset,measured,*,ball=None,request=ZERO):
    t = i/30.
    if ball is not None:
        marks = ([378.,345.],[378.,ball,13.],None)
        stroke.rebound.observe(t,marks,13.,58.,[0.,0.,.1],None)
    step = stroke.shape(request,offset,VERTICAL,[],[],58.,t,0.)
    return stroke.apply(step,offset,measured,VERTICAL)


def test_shared_lift_does_not_turn_an_idle_first_exchange_into_a_brake():
    s = Stroke8()
    assert not cycle(s,0,ZERO,ZERO).any()
    initial = np.radians([-1.2,-1.5,-2.5])
    out = cycle(s,1,ZERO,ZERO,request=initial)
    assert np.all(out<0.) and out[1]<out[0]
    assert np.degrees(out.sum())==pytest.approx(-3.4)
    # No physical travel and no new visual evidence. No extra pulse.
    assert not cycle(s,2,out,ZERO).any()


def test_encoder_braking_and_reload_repeat_without_a_clocked_trajectory():
    s = Stroke8()
    offset = cycle(s,0,ZERO,ZERO,ball=215,request=np.radians([-1.,-2.,-2.5]))
    # Two separate short flights. Enter the trough on a read where
    # the encoders show upward motion in each case.
    for i in (1,6):
        if i==1:
            assert not cycle(s,i,offset,ZERO,ball=260).any()
        else:
            offset += cycle(s,i,offset,np.radians([-.5]*3),ball=303)
        down = cycle(s,i+1,offset,np.radians([-.8]*3),ball=315)
        assert np.all(down>0.) and np.all(offset+down<=0.)
        offset += down
        up = cycle(s,i+2,offset,np.radians([-.9]*3),ball=288)
        assert np.all(up<0.)
        assert np.max(abs(np.degrees(up-down)))<=.58+1.e-8
        offset += up
        offset += cycle(s,i+3,offset,np.radians([-.7]*3),ball=285)
        offset += cycle(s,i+4,offset,np.radians([-.5]*3),ball=293)
    assert [p for _,p in s.phases].count("recover")==2
    assert [p for _,p in s.phases].count("rise")==2
    assert "return" in [p for _,p in s.phases]


@pytest.mark.parametrize("loss",["gap","stale","unwind","no_motion"])
def test_no_reload_from_lost_or_unusable_evidence(loss):
    s = Stroke8()
    offset = cycle(s,0,ZERO,ZERO,ball=210,request=np.radians([-1.,-2.,-1.5]))
    cycle(s,1,offset,ZERO,ball=255)
    down = cycle(s,2,offset,ZERO if loss=="no_motion" else offset*.6,ball=319)
    assert bool(down.any())==(loss!="no_motion")
    offset += down
    if loss=="gap":
        s.pause()
    if loss=="unwind":
        s.unloading = True
    i = 6 if loss=="stale" else 3
    assert not cycle(s,i,offset,offset*.6,ball=276).any()
    if loss!="no_motion":
        assert "rise" not in [p for _,p in s.phases]


def test_stalled_axis_never_borrows_a_missing_step():
    s = Stroke8()
    start = cycle(s,0,ZERO,ZERO,ball=215,request=np.radians([-1.,-1.,-2.]))
    start[0] = 0.
    cycle(s,1,start,ZERO,ball=260)
    down = cycle(s,2,start,start*.7,ball=318)
    up = cycle(s,3,start+down,start*.9,ball=276)
    assert down[0]==up[0]==0. and up[1]<0. and up[2]<0.
