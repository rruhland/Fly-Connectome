"""A carried ball never enters free flight, even when the controller fires."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.carried_score import Carried, RELEASE
from scripts.bouncing.carried_audit import score, trials


def world():
    return SimpleNamespace(ball=np.array([0.,0.,.24]),v=np.zeros(3),home=np.zeros(5),
                           pose=lambda q:(np.array([0.,0.,-q[3]]),np.array([0.,0.,1.])),
                           finished=None)


def test_carry_tracks_blade_independently_of_held_ball():
    w = world()
    path = Carried(w,"fast")
    w.ball[2] = .22
    path.advance(RELEASE,w.home)
    q = w.home.copy()
    q[3] = -.025
    path.advance(RELEASE+.2,q)
    assert w.ball[2]==pytest.approx(.22-.052)
    assert path.metrics()["rise_mm"]==25.
    path.advance(RELEASE+.82,w.home)
    assert w.ball[2]==pytest.approx(.22-.36*.26)
    assert path.metrics()["peak_mm"]==25.
    assert w.finished=="carried"
    with pytest.raises(ValueError):
        Carried(w,"fall")


def test_audit_rejects_motion_without_trigger_and_mismatched_timing():
    sample = dict(at=None,trigger=False,acquired=True,weight=0.,carried=False,
                  scene=[],initial_tick=1,shutter=5,timing=[20,20,0],lag_ms=40,delay_ms=39,
                  hits=[],case="hold",end="carried",peak_mm=0.,rise_mm=0.,gap_mm=170.)
    row = dict(prior=sample,relative=sample.copy())
    p = dict(cases=dict(gap=dict(first=1,rows=[row])))
    assert len(list(trials([p])))==1
    with pytest.raises(ValueError,match="Duplicate"):
        list(trials([p,p]))
    row["relative"]["peak_mm"] = 12.
    with pytest.raises(ValueError,match="movement"):
        list(trials([p]))
    row["relative"]["at"] = 120
    with pytest.raises(ValueError,match="time"):
        list(trials([p]))


def test_audit_counts_movement_and_failed_returns_only_after_false_starts():
    base = dict(trigger=False,acquired=True,peak_mm=0.,rise_mm=0.,gap_mm=140.,settled=None)
    moved = dict(base,trigger=True,peak_mm=21.,rise_mm=16.,gap_mm=65.,settled=False)
    rows = [dict(prior=base,relative=moved),dict(prior=moved,relative=base)]
    stats = score(rows,"relative")
    assert stats["saved"]==stats["added"]==stats["failed"]==stats["over20"]==1
    assert stats["median_mm"]==21.
