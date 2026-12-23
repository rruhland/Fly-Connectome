"""Desk 13. No cameras, network or physical motor controller."""
import pytest

from scripts.bouncing.desk import DeskFrames
from scripts.bouncing.onset_controls import controls, onset
from scripts.continual.bounce_onset import Pause

REF = [410.,385.,82.]


def feed(state,i,y=165.,w=120.,shift=0.,x=410.):
    mark = None if y is None else (x,y+shift,22.)
    wrist = None if w is None else (320.,w,25.)
    return state.observe(i/30,mark,wrist,[410.,385.+shift])


def held():
    frames = DeskFrames(REF,0.)
    frames.use_pause()
    for i in range(1,12):
        feed(frames.track,i)
        assert frames.locked(i/30)==(i>=7)
    return frames


def test_earliest_paired_departure_uses_table_height_only():
    frames = held()
    z = feed(frames.track,12,173.,130.)
    assert frames.track.released and frames.track.cue=="paired"
    assert z==pytest.approx((385-173)*.020/22-.026)
    assert feed(frames.track,13,193.,None)==pytest.approx((385-193)*.020/22-.026)
    state = held().track
    feed(state,12,173.,None)
    assert not state.released
    feed(state,13,189.,None)
    assert state.released and state.cue=="table"


def test_stationary_and_short_holds_do_not_trigger_and_old_evidence_expires():
    state = Pause(REF,firm=True)
    for i in range(1,5):
        feed(state,i)
    feed(state,5,184.,155.)
    assert state.rest is None and not state.released
    frames = held()
    feed(frames.track,12,165.,120.,11.)
    assert not frames.track.released
    assert not frames.locked(.7)
    feed(frames.track,23,197.,155.)
    assert not frames.track.released


def test_blank_table_never_launches_from_wrist_alone_in_ready():
    state = held().track
    feed(state,12,170.,123.)
    feed(state,13,None,141.)
    assert not state.released
    assert state.cue is None


def test_newest_completed_wrist_is_bounded_by_readout_and_table_time():
    def row(t,x):
        return dict(stamp=t,ball=[x,120,22],mode="auto",fast=True,blade=REF[:2])
    frames = DeskFrames(REF,0.)
    frames.use_pause()
    data = dict(table=[row(1.,410)],arm=[row(.97,1),row(1.03,2),row(1.04,3),row(1.07,4)])
    r = list(frames.take(data,1.035))
    assert r[0][-1][1][0]==2
    assert frames.wrist_times==[[1.03,1.03]]
    assert not list(frames.take(data,1.2))
    frames = DeskFrames(REF,0.)
    frames.use_pause()
    assert next(frames.take(data,1.2))[-1][1][0]==3
    assert next(DeskFrames(REF,0.).take(data,1.2))[-1][1][0]==1
    data["arm"][2]["processed"] = 1.21
    frames = DeskFrames(REF,0.)
    frames.use_pause()
    assert next(frames.take(data,1.2))[-1][1][0]==2


@pytest.mark.parametrize("case",["arc","move","empty","shake","outlier","hold","tremor","fall"])
def test_noisy_asynchronous_controls(case):
    for seed in (103700,103701):
        result = onset(controls(seed,case),[405,375,82])
        if case=="fall":
            assert 0<result["firm"]<200
        else:
            assert result["firm"] is None
