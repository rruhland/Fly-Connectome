"""Offline tests for optional ring guidance and rejected cue experiments."""
import pytest

from scripts.bouncing.departure_audit import case, detect
from scripts.bouncing.desk import DeskFrames
from scripts.continual.bounce_departure import Departure
from scripts.continual.bounce_guide import guide
from scripts.continual.bounce_onset import Pause
from scripts.continual.bounce_sightline import Sightline, lower_ring


BLADE = (320.,370.,76.)
RING = guide(BLADE,.23)
BALL = [320.,114.,20.]


def rows():
    return [(i*.05,BALL.copy(),None) for i in range(7)]


def test_requires_a_steady_table_track_and_space_above_contact():
    assert lower_ring(RING,BLADE,rows())==(320.,169.,20.)
    assert lower_ring(RING,BLADE,rows()[:5]) is None
    assert lower_ring(None,BLADE,rows()) is None
    assert lower_ring(RING,BLADE,[(t,p,BALL) for t,p,_ in rows()]) is None
    near = [(t,[320.,195.,20.],w) for t,_,w in rows()]
    assert lower_ring(guide(BLADE,.15),BLADE,near) is None
    blank = rows()
    blank[3] = (.15,None,None)
    assert lower_ring(RING,BLADE,blank) is not None
    blank[4] = (.20,None,None)
    assert lower_ring(RING,BLADE,blank) is None
    gap = rows()[:4]+[(.25,None,None),(.30,None,None)]
    assert lower_ring(RING,BLADE,gap) is None


@pytest.mark.parametrize("axis,offset",[(0,10),(1,9),(2,-7)])
def test_no_suggestion_during_motion_or_a_size_jump(axis,offset):
    track = rows()
    track[-1][1][axis] += offset
    assert lower_ring(RING,BLADE,track) is None


@pytest.mark.parametrize("saw,locked",[(False,False),(True,False),(False,True)])
def test_preview_is_one_shot_and_never_moves_after_a_lock_or_wrist_mark(saw,locked):
    sight = Sightline(RING,BLADE)
    samples = [dict(stamp=t,sampled=t+.01) for t,_,_ in rows()]
    marks = [(BLADE,p,w) for _,p,w in rows()]
    if saw:
        marks[1] = BLADE,BALL,BALL
    assert not sight.update(samples[:3],marks[:3],locked)
    moved = sight.update(samples,marks,False)
    assert moved==(not saw and not locked)
    assert sight.ring==(RING if saw or locked else (320.,169.,20.))
    assert not sight.update(samples*2,marks*2,False)
    assert all(row[1]==BALL for row in marks)


def test_earlier_departure_experiments_are_not_installed_on_ready_frames():
    frames = DeskFrames(BLADE,0.)
    frames.use_pause()
    assert type(frames.track) is Pause
    with pytest.raises(ValueError):
        Departure(BLADE,[],mode="unknown")
    # A wrist mark paired with two table frames supplies only one measurement.
    timing = [[1.0,1.005]]
    track = Departure(BLADE,timing,mode="clean")
    track.wrist = 1.,BALL
    rest = (1.,*BALL,BLADE[1],BALL)
    assert not track.changed(rest,[320.,130.,20.])
    timing.append([1.04,1.045])
    assert track.changed(rest,[320.,130.,20.])


def test_reposition_controls_are_stationary_before_the_change():
    for seed in (130900,130901):
        data = case(seed,"adjust")
        assert all(r["ball"] is None for r in data["arm"] if r["stamp"]<1.028)
        assert any(r["ball"] is not None for r in data["arm"] if r["stamp"]>1.5)
        assert detect(data,[405,375,82],end=1.95,modes=())==dict(prior=None)
