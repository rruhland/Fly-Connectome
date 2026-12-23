import json
from threading import Event

import numpy as np
import pytest

from scripts.bouncing.bridge import JOINTS
from scripts.bouncing.desk_score import HOME
from scripts.bouncing.lift import END, START, RETURN, test_lift as run_lift
from scripts.bouncing.ready import Ready
from scripts.bouncing.sandbox_demo import SANDBOX, fake
from scripts.experimental.tt1065_rotary_transfer import Arm


@pytest.mark.parametrize("speed,cap",[(35,150),(70,150),(70,300),(100,400)])
@pytest.mark.parametrize("cancel,tight",[(None,False),(START+4,False),(None,True)])
def test_lift_and_hold(tmp_path,cancel,tight,speed,cap):
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    f,c,s = fake()
    c.align(f.holding_targets,HOME.tolist()+[0.],[1]*6,verified=True)
    original = f.holding_targets.copy()
    if cap>150:
        from scripts.bouncing.console import drive_settings, Operator
        owner = Operator(tmp_path,stroke_speed=speed,arm_output=cap)
        owner.follower = f
        owner.settings = s = drive_settings(s,cap)
        owner.stop.set()
        owner.prepare_drive()
        assert list(f.applied_output_caps.values())==[150]*6
        owner.stop.clear()
        owner.prepare_drive()
        assert f.holding_targets==original
        assert [f.applied_output_caps[j] for j in JOINTS]==[cap]*5+[150]
        f.bus.motion_log.clear()
    if tight:
        c.calibration["shoulder_lift"]["range_min"] = original["shoulder_lift"]-11

    class Feed:
        fast = True
        now = 0.
        def wait(self,delay):
            self.now += delay
            f.bus.values["Present_Position"] = f.bus.values["Goal_Position"].copy()
        def is_set(self):
            return cancel is not None and len(f.bus.motion_log)>=cancel
        def read(self):
            mark = dict(mode="auto",fast=True,stamp=self.now,blade=[400,360])
            return dict(table=[mark],arm=[mark])
    feed = Feed()
    ctl = Ready(None,f,c,s,None,feed,feed,Event(),None,clock=lambda:feed.now,stroke_speed=speed)
    assert ctl.session(returning=True).settings.speed_degrees==35
    report = run_lift(ctl,Arm(),root=tmp_path)
    assert json.loads(next(tmp_path.glob("*.json")).read_bytes())==report
    assert report["complete"]==(cancel is None)
    assert report["drive"]["joints"]==list(JOINTS)
    assert report["drive"]["requested_speed_raw"]==round(speed*4095/360)
    assert report["speed_deg_s"]==speed
    assert report["acceleration_raw"]==100
    assert report["drive"]["requested_caps_raw"]==[cap]*5+[150]
    assert report["caps"]==[cap]*5+[150]
    assert all(row["output_caps_raw"]==report["caps"] for row in report["exchanges"])
    assert report["motion"]["pitch_cap_range_raw"]==[cap,cap]
    assert f.owned==set(JOINTS)
    assert f.bus.values["Goal_Position"]==f.bus.values["Present_Position"]
    assert len(report["loads"])==len(report["table"])==(cancel or END)
    assert report["motion"]["response_ms"][1:4]==[33]*3
    assert report["motion"]["estimated_lift_mm"]>10
    for i,r in enumerate(report["exchanges"]):
        delta = np.rad2deg(np.array(r["issued"][:5])-HOME)
        np.testing.assert_allclose(delta[[0,4]],0.,atol=1.e-7)
        assert r["issued"][5]==r["ref"][5]
        expected = [-11*360/4095,-1.75,-1.75] if tight else -1.75
        np.testing.assert_allclose(delta[1:4],expected if START<=i<RETURN else 0.,atol=.05)
    if cancel is None:
        assert original==f.holding_targets
