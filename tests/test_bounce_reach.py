"""Offline pitch-origin experiments and paired comparisons."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.reach_audit import verify
from scripts.bouncing.reach_score import Comparison
from scripts.continual.bounce_lift_range import FixedRange
from scripts.continual.bounce_reach import Opening, Reach, opening, replay, shift


def test_pitch_and_translation_controls():
    angle = np.deg2rad(6.)
    np.testing.assert_allclose(np.degrees(shift(angle,"relative")),[1.]*3)
    np.testing.assert_allclose(shift(angle,"inverted"),-shift(angle,"relative"))
    np.testing.assert_allclose(shift(-angle,"positive"),0.)
    np.testing.assert_allclose(np.degrees(shift(angle,"slide")),[-1.,0.,1.])
    with pytest.raises(ValueError):
        shift(angle,"reverse")


def test_measured_response_only():
    travel = [0.,0.,-1.5]
    np.testing.assert_allclose(np.degrees(opening(travel,"relative")),[.5]*3)
    np.testing.assert_allclose(np.degrees(opening(travel,"local")),[0.,0.,1.])
    np.testing.assert_allclose(opening(travel,"inverted"),-opening(travel,"relative"))
    np.testing.assert_allclose(opening(travel,"half"),opening(travel,"relative")/2)
    np.testing.assert_allclose(opening([0.,0.,.9],"relative"),0.)
    np.testing.assert_allclose(opening([0.]*3,"relative"),0.)


def test_translate_once_without_mutating_issued_history_or_future_lift():
    now = 1.
    window = SimpleNamespace(measured=np.array([0.,0.,-1.5]))
    offsets = []
    def original(action,offset,stride,weight):
        offsets.append(offset)
        return action

    response = Opening(original,lambda:now,window,FixedRange(),"relative")
    stride = np.deg2rad([1.,2.,1.,3.,1.])
    action = np.array([.1,-.2,-.3,-.1,.2])
    baseline = action.copy()
    offset = np.zeros(5)
    for now in (1.,1.10):
        np.testing.assert_array_equal(response(action,offset,stride,.1),baseline)
        assert response.reading is None
        assert np.allclose(np.degrees(response.observe(None)),.6)
    now = 1.133
    step = response(action,offset,stride,.1)
    np.testing.assert_allclose(np.degrees(stride*(step-action)),[0.,.5,.5,.5,0.])
    np.testing.assert_allclose(np.degrees(response.observe(None)),1.1)
    window.measured[:] = -2.
    now = 1.15
    np.testing.assert_array_equal(response(action,offset,stride,.1),baseline)
    np.testing.assert_allclose(np.degrees(offsets[-1]),[0.,-.5,-.5,-.5,0.])
    assert len(offsets)==4 and response.reading["travel"]==[0.,0.,-1.5]
    np.testing.assert_array_equal(action,baseline)
    np.testing.assert_array_equal(offset,0.)


def test_missing_camera_or_skipped_feedback_window_leaves_targets_unchanged():
    now = 0.
    clock = lambda:now
    def project(action,*args):
        return action
    policies = (Reach(project,[],[],{},[],clock,FixedRange(),"fixed"),
                Opening(project,clock,None,FixedRange(),"fixed"))
    action = np.arange(5.)
    for now in (0.,.10,.18,.30,.45):
        for policy in policies:
            assert policy(action,np.zeros(5),np.ones(5),.1) is action
            assert policy.reading is None


def test_prefix_replay_excludes_hold_and_future_travel():
    record = dict(active=1.,exchanges=[])
    for t,angle in ((.98,1.),(1.,.3),(1.1,.2),(1.133,-.9),(1.15,-5.)):
        record["exchanges"].append(dict(sampled=t,q=np.deg2rad([1.,.5,.8,angle,.2])))
    cue = replay(record)
    assert cue["time"]==1.133
    np.testing.assert_allclose(cue["travel"],[0.,0.,-1.2])
    record["exchanges"] = record["exchanges"][:3]
    assert replay(record) is None


def test_fork_matches_memory_and_rejects_early_divergence():
    panel = Comparison("fork_view_grip")
    memory = dict.fromkeys(panel.roles,None)
    weights = dict.fromkeys(panel.roles,0.)
    memory["prior"] = object()
    panel.previous["prior"] = object()
    weights["prior"] = .3
    panel.history(memory,weights)
    assert all(memory[k] is memory["prior"] and weights[k]==.3 and
               panel.previous[k] is panel.previous["prior"] for k in panel.roles)
    cue = dict(time=.8,travel=[0.,0.,-1.5])
    row = {k:dict(lead=4.,carried=True,weight=.3,at=167,targets=[],encoder=cue)
           for k in panel.roles}
    for k in panel.roles:
        if k!="prior":
            row[k].update(steer=cue,bias=opening(cue["travel"],k).tolist())
    assert verify(row)==300
    row["local"]["bias"] = [0.]*3
    with pytest.raises(ValueError,match="origin"):
        verify(row)
    row["local"]["bias"] = opening(cue["travel"],"local").tolist()
    row["half"]["targets"] = [[288,0,0,1,0,0]]
    with pytest.raises(ValueError,match="before evidence"):
        verify(row)
