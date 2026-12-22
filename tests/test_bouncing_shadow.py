"""Shadow protocol, geometry and recording tests without hardware."""
from datetime import datetime, timezone
import json
import time

import numpy as np
import pytest

pytest.importorskip("cv2")
from scripts.bouncing import bridge
from scripts.bouncing.cameras import Camera
from scripts.bouncing.learner import CL694, Stream, replay
from scripts.bouncing.optics import DropLine, pairs
from scripts.bouncing.shadow import feedback


def state():
    return dict(robot_name="SO-101-Arm", connected=True, demo=False, active=True, moving=False,
                thermal_stop=False, fault_latched=True, heartbeat_lost=False, follow_mode=None,
                policy_follow=dict(active=False), owned=[], agent_lease=dict(live=False, enabled=False),
                last_fault=dict(error="wrist_roll: inconsistent temperature samples"),
                cartesian=dict(alignment_verified=True, actual_q=[0.]*6,
                               constraints=dict(joint_limits=[[-2., 2.]]*6)),
                observed_at=datetime.now(timezone.utc).isoformat())


def test_only_conditional_free_arm_observation(monkeypatch):
    calls = []
    s = state()

    def read(path, body=None):
        assert body is None
        calls.append(path.split("?")[0])
        return {"state": s} if "observation" in path else s

    monkeypatch.setattr(bridge, "request", read)
    monitor = bridge.Monitor("test-session-owner")
    assert monitor.sample() is s
    assert calls == ["/manual/status", "/manual/agent/observation"]
    for change in [dict(thermal_stop=True), dict(owned=["wrist_roll"]), dict(fault_latched=False),
                   dict(agent_lease=dict(live=False, enabled=True)), dict(last_fault=dict(error="other fault"))]:
        s = {**state(), **change}
        calls.clear()
        assert monitor.sample() is s
        assert calls == ["/manual/status"]


def test_feedback_rejects_invalid_or_stale_encoders():
    assert feedback(state())[0].shape == (6,)
    for change in [dict(demo=True), dict(connected=False), dict(heartbeat_lost=True),
                   dict(observed_at="2021-01-01T00:00:00+00:00"), dict(thermal_stop=True)]:
        with pytest.raises(ValueError):
            feedback({**state(), **change})
    bad = state()
    bad["cartesian"]["actual_q"][1] = np.nan
    with pytest.raises(ValueError):
        feedback(bad)


def test_session_scoped_survey_and_absolute_replay(tmp_path, monkeypatch):
    from scripts.bouncing import shadow
    monkeypatch.setattr(shadow.Thread, "start", lambda self: None)
    cameras = [Camera(1), Camera(0)]
    app = shadow.Shadow(cameras)
    app.stream = stream = Stream(CL694())
    with pytest.raises(ValueError, match="link"):
        app.status(True,"survey")
    data = state()
    q = np.array([.017,-.49,-.48,.97,-.74])
    data["cartesian"]["actual_q"] = [*q,0.]
    app.linked = time.perf_counter()+10
    app.state = data
    status = app.status(True,"survey")
    assert not status["views"]["ready"]
    with pytest.raises(ValueError,match="16"):
        app.status(True,"fit")
    center = app.views.arm.pose(q)[0,:3]
    limits = np.tile([-2.,2.],(5,1))
    base = time.perf_counter()
    for i in range(12):
        point = center+[.01, .015, .226]
        stream.push(base+i/30, point, q+i*.0003, limits, absolute=True)
    # CL694 rounds the initial encoder sample to its native grid.
    assert stream.history[0]["offset"] == pytest.approx([.01,.015,.20], abs=.0005)
    assert stream.history[-1]["offset"] == pytest.approx(stream.history[0]["offset"])
    stream.push(base+12/30,point,q,limits,absolute=True,roll=35.)
    assert stream.history[-1]["restart"]
    assert stream.history[-1]["roll"] == 35.
    base_pose = stream.flight.player.arm.pose(q)
    shifted_pose = stream.candidate.player.arm.pose(q)
    np.testing.assert_allclose(base_pose[:,:3],shifted_pose[:,:3])
    assert not np.allclose(base_pose[:,3:],shifted_pose[:,3:])
    stream.push(base+13/30,point,q,limits,absolute=True,roll=35.)
    assert replay(stream.save(base+.4,tmp_path),stream.model)["verified_steps"] >= 11
    assert not app.status(True,"unlink")["views"]
    assert not stream.history


def test_passive_settling_preserves_measured_pose_and_unchanged_limits():
    s = state()
    s["follower_position_tolerance"] = 12
    s["cartesian"]["actual_q"][1] = -2.003
    q, limits, _ = feedback(s)
    assert q[1] == -2.003 and limits[1, 0] == -2
    s["cartesian"]["actual_q"][1] = -2.1
    with pytest.raises(ValueError):
        feedback(s)


def test_bracketed_pairs_require_matching_detections():
    a, b = Camera(1), Camera(0)
    a.samples.extend([(1., "orange", True, (10, 20, 9)), (1.04, "orange", True, (14, 24, 11))])
    b.samples.append((1.01, "orange", True, (7, 12, 8)))
    assert next(pairs([a,b], 0))[2][0] == pytest.approx([11,21,9.5])
    assert not list(pairs([a,b], 1.01))
    for frame in [(1.04, "orange", True, None), (1.04, "white", True, (14,24,11)),
                  (1.2, "orange", True, (14,24,11))]:
        a.samples[-1] = frame
        assert next(pairs([a,b], 0))[2] is None


def test_calibration_perspective_midpoint_and_invalidation(tmp_path):
    line, q, key = DropLine(), np.zeros(6), ("orange", True)
    bottom = np.array([[100.,200.,20.],[200.,300.,40.]])
    top = np.array([[100.,100.,25.],[200.,120.,30.]])

    def hold(point):
        for i in range(10):
            line.recent.append((i/30, point, q, key))
        line.capture(.34)

    hold(bottom)
    with pytest.raises(ValueError, match="vertical travel"):
        hold(bottom)
    hold(top)
    with pytest.raises(ValueError, match="Midpoint"):
        hold(top)
    mid = bottom + (top-bottom)*(bottom[:,2]/(top[:,2]+bottom[:,2]))[:, None]
    hold(mid)
    assert line.error_mm == 0.
    with pytest.raises(ValueError, match="outside"):
        line.heights(mid + [50,0,0])
    with pytest.raises(ValueError, match="pose"):
        line.check(q+.04, key)
    path = tmp_path/"reference.json"
    devices = [[1,0],[0,0]]
    line.save(devices, path)
    restored = DropLine.load(devices, path)
    restored.check(q, key)
    assert restored.heights(mid) == pytest.approx([.05,.05])
    with pytest.raises(ValueError, match="rotation"):
        DropLine.load(devices[::-1], path)


def test_online_shadow_and_local_reissue(tmp_path):
    model = CL694()
    assert model.strokes == 22 and len(model.example) == 101
    assert len(model.goal_example) == 101 and model.goal_example != model.example
    original = [a.copy() for a in model.bank.prior]
    stream = Stream(model)
    q = np.deg2rad([23,-109.4,91.4,38.9,-87.4])
    limits = np.tile([-2.8,2.8], (5,1))
    start = time.perf_counter()
    for i in range(420):
        z = .20 if i < 412 else .20-4.9*((i-412)/30)**2
        stream.push(start+i/30, np.array([0.,0.,z]), q, limits)
    assert stream.flight.outside and stream.flight.player.model.n > 0
    assert np.max(np.abs(stream.trace)) > .1
    for a, b in zip(original, model.bank.prior):
        np.testing.assert_array_equal(a, b)
    path = stream.save(start+14, tmp_path)
    assert replay(path, model)["verified_steps"] >= 298
    data = json.loads(open(path).read())
    data["samples"][-1]["delta"][0] += 1
    with open(path, "w") as f:
        json.dump(data, f)
    with pytest.raises(ValueError, match="mismatch"):
        replay(path, model)
    stream.push(start+16, np.zeros(3), q, limits)
    assert stream.velocity is None and stream.history[-1]["restart"]
    for i in range(1,50):
        elapsed = (i%12)/30
        z = 4.905*elapsed*(.4-elapsed)
        stream.push(start+16+i/30, np.array([0.,0.,z]), q, limits)
    assert sum(r["restart"] for r in stream.history if r["t"] > start+16) == 1
    assert len(stream.candidate.goal.updates) >= 2
    assert stream.trace != stream.goal_trace
    path = stream.save(start+18,tmp_path)
    data = json.loads(open(path).read())
    data["samples"][-1]["goal_delta"][0] += 1
    with open(path,"w") as f:
        json.dump(data,f)
    with pytest.raises(ValueError, match="Goal proposal mismatch"):
        replay(path,model)
