from dataclasses import replace

import pytest

from scripts.continual import field_receipts as camera, wrist_entry106 as learner


def fr(t,y,ball=None):
    return camera.Frame(t,t+.005,(320.,360.),ball,(238.,y,20.),t,t+.002,False,None)


def test_registration_monotone_and_guarded():
    assert learner.bearing(100)>learner.bearing(300)>learner.bearing(450)
    for y in (-1,640,float('nan')):
        with pytest.raises(ValueError):
            learner.bearing(y)


def test_closed_pair_needed_for_write():
    m=learner.Transfer((.04,.19))
    e=learner.Entry(m)
    blade=(320.,360.,86.)
    a=fr(.10,240.,(320.,127.,22.))
    b=replace(fr(.13,240.,(320.,127.,22.)),wrist_stamp=.12,wrist_processed=.125)
    e.step([a],blade,.106,.1)
    assert not m.updates
    e.step([b],blade,.14,.13)
    assert m.updates==1 and len(e.samples)==1
    expected=e.samples[0]
    assert expected[0]==.1
    assert expected[3]==pytest.approx(expected[2]-(.04+.19*expected[1]))


def test_blind_descent_without_held_wrist_never_opens():
    m=learner.Transfer((.04,.19))
    blade=(320.,360.,86.)
    e=learner.Entry(m)
    for i in range(8):
        a=fr(.03*i,175.+10*i,(320.,50.+10*i,24.))
        assert e.step([a],blade,.03*i+.007,a.stamp) is None
    assert e.lock is None


def test_wrong_clocks_rejected():
    m=learner.Transfer((.04,.19))
    e=learner.Entry(m)
    blade=(320.,360.,86.)
    with pytest.raises(ValueError):
        e.step([fr(.1,235.)],blade,.104,.1)
    with pytest.raises(ValueError):
        e.step([replace(fr(.1,235.),wrist_processed=.2)],blade,.11,.1)


def test_one_cue_after_occlusion_cannot_authorize_a_release():
    blade=(320.,360.,86.)
    m=learner.Transfer((.04,.19))
    e=learner.Entry(m)
    for i in range(5):
        assert e.step([fr(i*.033,141.)],blade,i*.033+.01,None) is None
    assert e.lock is not None
    assert e.step([fr(.165,146.)],blade,.175,None) is None
    assert e.step([fr(.198,165.)],blade,.208,None) is None
    cue=e.step([fr(.231,191.,(320.,70.,26.))],blade,.241,.231)
    assert cue[0]==.231 and cue[2]<-.46
    assert e.step([fr(.264,221.,(320.,112.,26.))],blade,.274,.264) is None


def test_frozen_reversed_and_failures():
    frozen=learner.Transfer((.04,.19),"frozen")
    train=learner.Transfer((.04,.19))
    reverse=learner.Transfer((.04,.19),"reverse")
    for m in (train,frozen,reverse):
        m.lesson(.8,.22,1.)
    assert train.read(.8)>frozen.read(.8)>reverse.read(.8)
    assert frozen.save()==[0.,0.,0]
    assert train.updates==reverse.updates==1
    train.lesson(.8,25.,1.)
    assert train.updates==1
