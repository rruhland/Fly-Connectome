"""Causal pitch unloading and matched outcome accounting, offline."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.unwind_audit import compare, triple
from scripts.continual.bounce_unwind import Early, Unwind, first_crossing, relax


def marks():
    return [dict(stamp=i*.04,sampled=i*.04+.01,point=[0.,0.,z])
            for i,z in enumerate([.20,.20,.20,.20,.18])]


def test_only_raised_goals_are_shortened_before_existing_limits():
    offset = np.deg2rad([2.,-4.,1.,-2.,1.])
    stride = np.deg2rad([1.,2.,3.,4.,2.])
    action = np.array([-.4,-.2,-.2,.6,.2])
    original = action.copy()
    before = offset+stride*action
    out = relax(action,offset,stride,.85)
    assert out[1]>0.
    np.testing.assert_allclose(offset+stride*out,before*[1.,.15,1.,1.,1.])
    np.testing.assert_array_equal(action,original)
    with pytest.raises(ValueError):
        relax(action,offset,stride,1.01)


def test_crossing_uses_release_prefix_only_and_rejects_elapsed_arrival():
    rows = marks()
    origin = np.zeros(3)
    expected = first_crossing(rows,origin,.17)
    assert expected==pytest.approx(.248)
    assert first_crossing(rows,origin,.26) is None
    assert first_crossing(rows[-2:],origin,.17) is None
    rows.append(dict(stamp=.161,sampled=.20,point=[0.,0.,.14]))
    assert first_crossing(rows,origin,.17)==expected


def test_one_short_window_no_refresh_and_no_invented_fallback():
    rows = marks()
    follow = SimpleNamespace(samples=rows,seen=False)
    now = .17
    stroke = Early(object(),follow,np.zeros(3),lambda:now)
    fixed = Early(object(),follow,np.zeros(3),lambda:now,fixed=True)
    empty = Early(object(),SimpleNamespace(samples=[],seen=False),np.zeros(3),lambda:now)
    action = np.full(5,-.2)
    args = (action,np.zeros(5),np.full(5,.05),0.)
    for model in (stroke,fixed,empty):
        assert model(*args) is action
    rows.clear()
    empty.follow.samples = marks()
    now = .25
    assert stroke(*args)[2]==pytest.approx(-.03)
    assert fixed(*args) is action
    assert empty(*args) is action
    now = .36
    assert stroke(*args) is action
    assert stroke.changes==1


def test_observed_comparison_cannot_repeat_or_reuse_an_old_mark():
    rows = marks()
    follow = SimpleNamespace(samples=rows,seen=True)
    stroke = Unwind(object(),follow)
    action = np.full(5,-.2)
    args = (action,np.zeros(5),np.full(5,.05),0.)
    assert stroke(*args) is action
    rows.append(dict(stamp=.20,point=[0.,0.,.21]))
    assert stroke(*args)[1]>action[1]
    assert stroke(*args) is action
    rows.append(dict(stamp=.24,point=None))
    assert stroke(*args) is action


def test_triples_need_three_assists_and_settled_return():
    hit = dict(speed=.1,active=True,rise=48,ms=200)
    win = dict(hits=[hit]*3,settled=True,targets=[[245,1,0,0,0,0]])
    failed = dict(win,settled=None,targets=[])
    assert triple(win)==1 and triple(failed)==0
    assert triple(dict(win,hits=[hit,hit,dict(hit,active=False)]))==0
    rows = [dict(a=win,b=failed),dict(a=failed,b=win),dict(a=win,b=failed)]
    result = compare([dict(transfer=True,cases=dict(drive=dict(rows=rows)))],"a","b")
    assert result==dict(gained=2,lost=1,before=0,early=0,changed=1,without_best=0)


def test_changed_physics_uses_matched_hidden_draw_and_runs_once():
    from scripts.bouncing.unwind_score import Comparison
    study = Comparison("physics")
    draws = []
    for k in study.roles:
        world = SimpleNamespace(ball=np.zeros(3))
        capture = lambda t,w:None
        camera = SimpleNamespace(capture=capture,times=(.01,.027))
        study.vary_world(camera,k)
        camera.capture(0.,world)
        assert camera.capture is capture
        assert .135<world.ball[2]-.026<.292 and 7.<world.g<13.
        draws.append((world.ball[2],world.g,world.bounce,world.friction))
    assert len(set(draws))==1
