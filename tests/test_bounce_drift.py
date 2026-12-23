"""Offline lateral drift, causal timing and separation of simulated interventions."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.edge_score import Sessions, change_plant, experiment, forecast, install
from scripts.bouncing.edge_review import review
from scripts.bouncing.plate_score import RELEASE
from scripts.continual.bounce_drift import Drift, displacement, early_drift
from scripts.continual.bounce_equilibrium import Equilibrium


def trajectory(sign=1.,radius=75):
    samples,marks = [],[]
    for dt,u,h in [(-.22,0.,2.),(-.16,0.,2.),(-.08,0.,1.7),(.01,0.,1.),
                   (.05,.1,.35),(.10,.2,.8),(.15,.3,1.3),(.20,.4,1.6),(.25,.5,1.4)]:
        samples.append(dict(stamp=RELEASE+dt,sampled=RELEASE+dt+.04,point=[0.,0.,.076*h]))
        marks.append([None,[300+sign*u*radius,350-h*radius,.26*radius],None])
    return samples,marks,RELEASE,(300,350,radius)


@pytest.mark.parametrize("r,sign",[(60,1.),(110,-1.)])
def test_direction_and_first_decision_are_causal(r,sign):
    rows,marks,active,blade = trajectory(sign,r)
    assert displacement(rows,marks,active,blade)==pytest.approx(.45*sign)
    assert early_drift(rows[:6],marks[:6],active,blade) is None
    first = early_drift(rows[:7],marks[:7],active,blade)
    assert first==pytest.approx((RELEASE+.19,.58*sign))
    marks[7][1][0] = 27.
    assert early_drift(rows,marks,active,blade)==first
    assert displacement(rows,marks,None,blade) is None
    assert early_drift(rows,marks,None,blade) is None


def test_no_held_reference_no_reversal_or_missing_marks():
    rows,marks,active,blade = trajectory()
    assert displacement(rows[2:],marks[2:],active,blade) is None
    for m in marks[5:]:
        m[1][1] = 340.
    assert early_drift(rows,marks,active,blade) is None
    assert displacement(rows,marks,active,blade) is None
    rows,marks,active,blade = trajectory()
    for i in range(5,len(rows)):
        if i%2:
            marks[i][1] = None
        else:
            rows[i]["point"] = None
    assert early_drift(rows,marks,active,blade) is None
    assert displacement(rows,marks,active,blade) is None


def test_legacy_tracks_stay_in_pixels_and_desk_tracks_use_their_own_reference():
    rows,marks,active,blade = trajectory()
    data = dict(samples=rows,marks=marks,active=active,
                survey=dict(profile="orange-contact",blade_px=11.6))
    legacy = review(data)
    assert legacy["turn"]==dict(low_ms=50,span_ms=150,rise_px=93.8,dx_px=22.5,blade_marks=0)
    assert legacy["projected_radii"] is legacy["drift_radii"] is None
    data["survey"] = dict(profile="desk1",blade=blade)
    current = review(data)
    assert current["decision_ms"]==190
    assert current["projected_radii"]==pytest.approx(.58)
    assert current["drift_radii"]==pytest.approx(.45)
    data["active"] = None
    assert review(data)["turn"] is None


def test_advice_expires_and_suppresses_inconsistent_directions():
    history = Drift()
    history.observe(.6)
    assert history.offset()==0.
    history.observe(-.6)
    assert history.offset()==0.
    history.observe(.6)
    assert history.offset()==-.30
    for _ in range(4):
        history.observe(None)
    assert history.offset()==0.


def test_scoring_uses_decision_time_and_never_supplies_outcomes_to_predictor():
    rows,marks,active,blade = trajectory()
    trial = SimpleNamespace(samples=rows,marks=marks,active=active,
                            frames=SimpleNamespace(track=SimpleNamespace(blade=blade)))
    result = dict(hits=[{},dict(ms=340)],end_ms=750)
    forecast(trial,"relative",result)
    assert result["lead"]==150
    result.update(hits=[{}],end_ms=180)
    forecast(trial,"relative",result)
    assert result["lead"]==-10
    assert result["crossing"]==pytest.approx(.58)


def camera_world(ref=(300,350,80)):
    cam = SimpleNamespace(horizontal=np.array([0.,1.]),capture=lambda t,w: w.ball.copy(),
                          r=70.,scale=1000.,reference=ref,origin=(300,350))
    world = SimpleNamespace(ball=np.array([0.,0.,.2285]),home=np.zeros(5),mount=np.ones(2),
                            pose=lambda q: (np.ones(3),np.array([.1,0.,.995])))
    return cam,world


def test_session_offsets_require_a_visible_ring_and_reset_between_setups():
    sessions = Sessions(4,fps=30)
    for i,ref in enumerate([(300,350,80)]*3+[None,(300,350,80)]):
        cam,world = camera_world(ref)
        world.mount *= 1+i
        original = cam.capture
        sessions.placement(cam,"relative")
        pos = cam.capture(0.,world)
        assert cam.capture is original
        assert pos[1]==pytest.approx(-.024 if i==2 else 0.)
        np.testing.assert_allclose(world.mount,5. if i==4 else 1.)
        sessions.history["relative"].observe(.6)


def test_flat_intervention_preserves_center_and_only_changes_world_normal():
    cam,world = camera_world()
    change_plant(cam,"flat")
    cam.capture(0.,world)
    np.testing.assert_array_equal(world.blade,np.ones(3))
    np.testing.assert_array_equal(world.normal,[0.,0.,1.])
    np.testing.assert_array_equal(world.mount,[1.,1.])


def test_fake_bus_trim_respects_existing_pitch_room():
    samples,_,active,_ = trajectory()
    q = np.zeros(5)
    action = np.array([.1,-.1,-.1,-.1,.2])
    t = SimpleNamespace(active=active,home=q,stride=np.deg2rad(np.full(5,3.)),
                        choose=lambda q,ref: action.copy(),samples=samples[:-1],
                        lift_range=True,equilibrium=Equilibrium(trim=True),
                        limits=np.tile([-1.,1.],(5,1)))
    t.equilibrium.offset[1] = np.deg2rad(1.25)
    install(t,"relative")
    np.testing.assert_allclose(t.choose(q,q),action)
    result = t.choose(np.deg2rad([0,-3,-3,-3,0]),q)
    np.testing.assert_allclose(result,[.1,0.,.2,.2,.2])


def test_no_advice_yet_means_identical_public_controller_trace():
    result = experiment("drift",110200,1,slow=True)
    for case in result["cases"].values():
        row, = case["rows"]
        for key in ("relative","wrong","last"):
            assert row[key]==row["prior"]


def test_forecast_groups_partition_all_drops_on_the_fake_bus():
    result = experiment("forecast",111300,1,slow=True)
    for key,summary in result["summary"].items():
        groups = summary["forecast"]
        assert sum(group["n"] for group in groups.values())==2
        assert sum(group["edge"] for group in groups.values())==sum(summary["edge_after"][:3])
        for case in result["cases"].values():
            r = case["rows"][0][key]
            assert r["lead"] is None or r["after_queue"]<r["lead"]
