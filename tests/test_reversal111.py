from types import SimpleNamespace as Packet
import pytest
from scripts.continual import reversal111 as app

BLADE=(300.,320.,76.)


def sample(t,h,y,lateral=0.,new=True,r=20.,wait=.005):
    return Packet(stamp=t,processed=t+wait,face=BLADE,ball=(300+lateral,320.-h,r),
                  wrist=(215.,y,27.),wrist_repeated=not new,wrist_stamp=t,wrist_processed=t+wait)


def up(v=1.1):
    return Packet(stamp=.106,lateral=.016,dt=.033,height=.05+v*.033,speed=v)


def test_abrupt_approach_can_bridge_missing_elongated_down_track():
    d=app.Detector()
    d.push([sample(.01,163.,215.),sample(.04,92.,266.,r=38.)],BLADE,.06)
    read=d.read(up())
    assert read is not None and read[1]==.04 and read[-2]<-2.
    assert not d.read(None)
    d.push([],None,.09)
    assert not d.read(up())


def test_still_and_repeated_wrist_do_not_establish_approach():
    for p in (sample(.04,92.,216.),sample(.04,92.,268.,new=False)):
        d=app.Detector()
        d.push([sample(.01,164.,215.),p],BLADE,.06)
        assert not d.read(up())


def test_slow_turn_is_rejected_independently_of_ordinary_approval():
    r=[]
    for rule in (False,True):
        d=app.Detector(rule)
        d.push([sample(.01,82.,215.),sample(.04,61.,240.)],BLADE,.06)
        r.append(d.read(up(.35)))
    assert r[0][0]<0. and r[1] is None


def test_duplicate_and_future_exposure_rejected():
    with pytest.raises(ValueError):
        app.Detector().push([sample(.01,164.,215.)],BLADE,.012)
    with pytest.raises(ValueError):
        app.Detector().push([sample(.01,164.,215.)]*2,BLADE,.04)
    wrist=sample(.01,164.,215.)
    wrist.wrist_processed=.05
    with pytest.raises(ValueError):
        app.Detector().push([wrist],BLADE,.04)


def test_horizontal_jump_and_downward_mark_are_not_enough():
    d=app.Detector()
    d.push([sample(.01,164.,215.),sample(.04,98.,260.,lateral=61.)],BLADE,.05)
    assert not d.read(up())
    d.push([sample(.07,40.,290.,lateral=61.)],BLADE,.09)
    assert not d.read(up(-.8))
    assert not d.read(up())


def test_reversal_requires_already_seen_descent():
    d=app.Detector()
    d.push([sample(.05,164.,215.),sample(.08,98.,260.)],BLADE,.09)
    assert d.read(up()) is None
