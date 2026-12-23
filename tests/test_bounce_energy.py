from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.arrival_score import jittered
from scripts.bouncing.camera_timing import replay
from scripts.bouncing.energy_audit import summarize
from scripts.bouncing.energy_score import audit, drive, rise
from scripts.bouncing.exposure_score import Exposure
from scripts.bouncing.gain_score import Comparison
from scripts.bouncing.plate_score import DT, RELEASE, World
from scripts.bouncing.relay_score import initialize_world
from scripts.bouncing.sluggish_score import wrist_drives
from scripts.continual.bounce_ascent import Recent
from scripts.continual.bounce_pitch import PITCH
from scripts.continual.bounce_reserve import Reserve, demand, flight


@pytest.mark.parametrize("study",["short","physics"])
def test_keep_both_renderers_after_world_setup(study):
    body = wrist_drives({20})["closest_20"]
    cam = Exposure(body,np.random.default_rng(55),wrist_blur=True)
    replay(cam,jittered(20,800))
    comp = Comparison(study)
    starts = []
    initialize_world(cam,lambda w:starts.append((w.ball[2],w.bounce)))
    comp.vary_world(cam,"relative")
    comp.placement(cam,"relative")
    world = SimpleNamespace(ball=np.array([0.,0.,.22]),v=np.zeros(3),blade=np.zeros(3),events=[])
    for i in range(60):
        cam.capture(i*DT,world)
    assert starts==[(world.ball[2],world.bounce)]
    assert world.ball[2]!=.22
    assert .45<=world.bounce<=(.6 if study=="short" else .9)
    for stream in ("table","arm"):
        assert len(cam.rows[stream])>=2
        for row in cam.rows[stream]:
            assert "spots" in row
            if stream=="table":
                assert {"registered","edge_color"}<=row.keys()


def test_contact_diagnostic_leaves_flight_and_spin_alone():
    q = np.zeros(5)
    jac = np.zeros((3,5))
    jac[2,1:4] = [-.21,-.15,-.10]
    arm = SimpleNamespace(tangent=lambda _:jac)
    a,b = [World(arm,q.copy(),np.random.default_rng(42)) for _ in range(2)]
    body = wrist_drives({30})["gap_30"]
    fast = drive(body,"fast")
    assert body.speeds[1:4]==(0,0,11.)
    assert fast.speeds[1:4]==(70.,70.,70.)
    assert fast.lag==body.lag and drive(body,"quick").lag==0.
    records = audit(a,fast)
    for i in range(145):
        q[3] = -.15*DT*i
        for world in (a,b):
            world.advance(RELEASE+(i+1)*DT,q)
        np.testing.assert_array_equal(a.v,b.v)
        np.testing.assert_array_equal(a.spin,b.spin)
    assert a.events==b.events
    assert len(records)==len(a.events)>=1
    hit = records[0]
    assert hit["best"]>=hit["peak"]>hit["still"]
    assert hit["peak"]==pytest.approx(a.events[0]["rise"],abs=.06)
    assert rise([0,0,-1.],9.81,.15)==0.


def marks(*pairs):
    return [dict(stamp=t,point=None if h is None else [0.,0.,h]) for t,h in pairs]


def test_estimate_observed_arc_only():
    home = np.zeros(3)
    arc = marks((.10,0.),(.15,.04),(.20,.055475))
    wait,apex = flight(arc,home,0.,.21)
    assert apex==pytest.approx(.055475+.06425**2/19.62)
    assert wait==pytest.approx((np.sqrt(19.62*apex)+.06425)/9.81-.0725)
    assert flight(arc,home,.16,.21) is None
    assert flight(arc,home,0.,.29) is None
    for pair in ((.22,None),(.22,.048),(.22,.012),(.33,.06),(.205,.06)):
        assert flight(marks((.20,.04),pair),home,0.,.34 if pair[0]==.33 else .23) is None
    assert demand(arc,home,0.,apex) is None
    held = marks((-.20,.18),(-.15,.18),(-.10,.18))
    assert demand(held+arc,home,0.,apex)>0
    assert demand(held+arc,home,0.,.12)==0.


def test_bounded_reuse_only_on_responsive_opening(monkeypatch):
    now = [1.21]
    f = SimpleNamespace(samples=marks((1.10,0.),(1.15,.04),(1.20,.055475)))
    monkeypatch.setattr(Recent,"__call__",lambda self,action,*args:action)
    r = Reserve(SimpleNamespace(),f,np.zeros(3),lambda:now[0],[],[],rule="strong")
    r.start_time = 1.
    assert callable(r.fraction)
    a = np.zeros(5)
    r.lift[:] = [-.5,0.,-.15]
    def act():
        return r(a,a,np.ones(5),0.)
    assert act() is a
    r.peak = .15
    np.testing.assert_allclose(act()[PITCH],[-1.,0.,-.30])
    assert r.boost==[210]
    now[0] = r.until
    assert act() is a
    now[0] = 1.48
    assert act() is a
    assert not a.any()


def test_score_missed_drops_separately_from_second_contact_capacity():
    hit = dict(active=True,rise=46.,speed=.05,ms=200)
    impact = dict(still=30.,peak=46.,best=52.)
    r = dict(hits=[hit,hit],impacts=[impact,impact],at=100,boost=[140],
             acquired=True,trigger=True,settled=True)
    miss = dict(hits=[],impacts=[],acquired=False,trigger=False,settled=False)
    panel = dict(study="short",first=200000,count=2,fps=None,recorded=False,reverse=False,
                 transfer=True,summary=dict(relative={}),
                 cases=dict(drive=dict(rows=[dict(relative=r),dict(relative=miss)])))
    only, = summarize(panel)
    assert only["n"]==2 and only["second"]==only["repeat"]==only["changed"]==1
    assert only["peak_45"]==only["best_45"]==1
    assert only["still_45"]==only["premature"]==0
    r["impacts"].pop()
    with pytest.raises(ValueError,match="Missing simulated contact"):
        list(summarize(panel))
