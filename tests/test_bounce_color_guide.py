"""A single camera may guide the hand, but may not prime a motor action."""
import numpy as np
import pytest

from scripts.bouncing.color_guide_audit import run
from scripts.bouncing.desk import DeskFrames
from scripts.continual.bounce_color_guide import ColorGuide,low_hold
from scripts.continual.bounce_guide import guide


BLADE = (380.,375.,76.)
RING = guide(BLADE,.20)
CANDIDATE = (380.,149.,20.,58,1.)


def simulate(case):
    frames = DeskFrames(BLADE,0.)
    frames.use_pause()
    sight = frames.preview = ColorGuide(RING,BLADE)
    marks,samples = [],[]
    for i in range(9):
        stamp = .05*(i+1)
        spot = CANDIDATE
        if case=="moving":
            spot = (380.,149.+i*4,20.,58,1.)
        if case=="colors" and i%2:
            spot = (380.,149.,20.,-1,1.)
        if case=="far":
            spot = (430.,149.,20.,58,1.)
        shift = np.array([[1.,0.,30.],[0.,1.,-10.]])
        raw = (spot[0]-30.,spot[1]+10.,*spot[2:])
        common = dict(stamp=stamp,mode="auto",fast=False,ball=None)
        table = dict(common,spots=[raw]*(2 if case=="ambiguous" else 1),
                     registered=dict(scene=4,ball=None,blade=BLADE[:2],
                                     transform=None if case=="unaligned" else shift))
        wrist = dict(common,spots=[],processed=stamp+.006)
        if case=="missing":
            wrist.pop("spots")
        if case=="future":
            wrist["processed"] += .02
        if case=="paired" and i==2:
            wrist["spots"] = [spot]
        if case=="orange" and i==1:
            wrist["ball"] = spot[:3]
        sampled = stamp+.01
        for t,_,blade,_,pair in frames.take(dict(table=[table],arm=[wrist]),sampled):
            frames.track.observe(t,*pair,blade)
            marks.append((blade,*pair))
            samples.append(dict(stamp=t,sampled=sampled))
        sight.update(samples,marks,case=="locked")
        assert not frames.track.released
    return sight,frames,marks


def test_registered_table_only_guides_once_and_never_supplies_a_motor_mark():
    sight,frames,marks = simulate("clear")
    assert sight.done and sight.ring==(380.,204.,20.)
    assert sight.changed["unpaired_color"] is True
    assert frames.track.rest is None and frames.track.anchor is None
    assert frames.palette.pair is None
    assert all(t is None and w is None for _,t,w in marks)


@pytest.mark.parametrize("case",["missing","future","paired","orange","locked","moving",
                                 "ambiguous","colors","far","unaligned"])
def test_no_new_suggestion_on_bad_evidence(case):
    sight,_,_ = simulate(case)
    assert sight.changed is None and sight.ring==RING


@pytest.mark.parametrize("case,result",[("hold","held"),("absent","waiting"),("drop","fall")])
def test_rendered_wrist_edge_and_hand_transition(case,result):
    assert run(154400,case)==result


def test_low_ball_advice_requires_steady_fresh_marks_in_both_cameras():
    samples = [dict(stamp=i*.05) for i in range(7)]
    low = (380.,280.,20.)
    high = (380.,230.,20.)
    def advice(a,b=low,now=.31):
        return low_hold(RING,BLADE,samples,[(BLADE,a,b)]*7,now)
    assert advice(low)
    assert not advice(high) and not advice(low,None) and not advice(low,now=.5)
    assert not advice((450.,280.,20.))
    marks = [(BLADE,high if i<2 else low,low) for i in range(7)]
    assert not low_hold(RING,BLADE,samples,marks,.31)
