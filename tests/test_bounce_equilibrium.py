from functools import partial
import json

import numpy as np
import pytest

from scripts.bouncing.console import motion_text
from scripts.bouncing.desk_score import HOME, start
from scripts.bouncing.equilibrium_score import (CL694, PROFILES, build, mount, run,
                                                 situation)
from scripts.bouncing.lift import Lift
from scripts.bouncing.practice import replay, save
from scripts.bouncing.sandbox_demo import SANDBOX
from scripts.continual.bounce_equilibrium import Equilibrium
from scripts.continual.bounce_motion import lift_note, motion_report
from scripts.experimental.tt1065_rotary_transfer import Arm


def test_estimate_is_axis_specific_robust_and_preserves_motion():
    state = Equilibrium()
    bias = np.deg2rad([.09,-.65,.7,1.,2.1])
    for i in range(9):
        state.hold(HOME+bias+(1. if i in (3,5) else 0.),HOME)
    np.testing.assert_allclose(np.rad2deg(state.offset),[0.,-.65,.7,1.,0.])
    q = HOME+bias
    np.testing.assert_allclose(state.relative(q+.01)-state.relative(q),.01)
    for _ in range(7):
        state.hold(HOME,HOME)
    assert not state.offset.any()
    with pytest.raises(ValueError):
        state.hold([0.]*4,HOME)


def test_lift_uses_remaining_shoulder_room_without_moving_other_axes_farther():
    limits = np.stack((HOME-.5,HOME+.5),axis=1)
    assert lift_note(HOME,limits)==""
    limits[1,0] = HOME[1]-11*2*np.pi/4095
    assert "Shoulder" in lift_note(HOME,limits)
    test = Lift(HOME,Arm(),limits)
    assert test.target[1]==limits[1,0]
    np.testing.assert_allclose(np.degrees(HOME-test.target),[0.,11*360/4095,1.75,1.75,0.])
    limits[1,0] = HOME[1]+.01
    with pytest.raises(ValueError,match="outside"):
        Lift(HOME,Arm(),limits)


def test_backswing_uses_positive_deflection_only_and_never_expands_room():
    hold = Equilibrium(translate=False,trim=True)
    q = HOME+np.deg2rad([0.,-.65,1.,1.32,0.])
    hold.hold(q,HOME)
    np.testing.assert_array_equal(hold.relative(q),q)
    np.testing.assert_allclose(np.degrees(hold.room(np.deg2rad(.6))),[.6,.25,0.])


def test_contributions_use_the_same_peak_and_show_opposing_motion():
    def row(i,q):
        return dict(sampled=i/30,q=q,ref=HOME,issued=HOME)
    final = HOME+np.deg2rad([0.,-1.,.25,-1.,0.])
    record = dict(active=0.,exchanges=[row(0,HOME),row(1,HOME)],
                  terminal_feedback=row(2,final))
    m = motion_report(record,Arm())
    parts = m["peak_axes_mm_s"]
    assert abs(sum(parts)-m["estimated_up_mm_s"])<1.
    assert parts[1]>0>parts[2] and parts[3]>0
    assert "peak" in motion_text(m)[1]
    record["terminal_feedback"] = row(2,HOME)
    assert motion_report(record,Arm())["peak_axes_mm_s"] is None


@pytest.mark.skipif(not (SANDBOX/"tests/bridge_fake.py").is_file(),reason="Requires Sandbox fixture")
def test_estimator_uses_only_hold_and_keeps_loaded_encoder_evidence(tmp_path):
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    body = PROFILES["bright"]
    bias,counts = situation(96402,False,"loaded")
    def configure(t):
        t.pitch_weight = 0.
        t.use_follow_through()
        t.equilibrium = Equilibrium(trim=True)
    result,t = run(model,arm,96402,body,"pan",configure=configure,
                   start_factory=partial(start,lift_counts=(counts,160,160)),
                   **mount(body,bias,False))
    assert result["trigger"]
    assert counts==11
    assert t.home[1]-t.limits[1,0]==pytest.approx(11*2*np.pi/4095)
    held = [r for r in t.session.log if r["sampled"]<t.active]
    assert len(held)>=7
    assert all(not r["wrote"] for r in held)
    reference = Equilibrium()
    for row in held:
        reference.hold(row["q"][:5],row["ref"][:5])
    np.testing.assert_allclose(t.equilibrium.offset,reference.offset)
    np.testing.assert_allclose(t.equilibrium.offset,bias,atol=np.deg2rad(.10))
    assert all(r["issued"][1]>=t.limits[1,0]-1.e-9 for r in t.session.log)
    assert t.drop.learner.export().updates>0
    path = save(t,"Demo",demo=True,root=tmp_path)
    assert replay(model,path)["verified"]==len(t.session.log)
    data = json.loads(path.read_bytes())
    data["equilibrium"]["offset"][1] += .1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="Hold estimate mismatch"):
        replay(model,path)
