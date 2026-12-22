"""No camera handles, LeLab sessions or physical commands in these tests."""
from types import SimpleNamespace
import time

import numpy as np
import pytest

from scripts.bouncing import bridge

OWNER = "test-session-owner"


@pytest.fixture
def lab(monkeypatch):
    cart = dict(active=False, alignment_verified=True, source_q=[0.] * 5 + [.22],
                visual=dict(enabled=False), source=dict(id="start"), profile_id="alignment",
                pending=False, staged_id=None, constraints=dict(joint_limits=[[-1., 1.]]*6),
                stage_error=None, actual_q=[0.] * 6)
    state = dict(robot_name="SO-101-Arm", active=True, connected=True, mode="pose", demo=False,
                 moving=False, owned=list(bridge.JOINTS), follow_mode=None, agent_lease=dict(enabled=False, live=False),
                 policy_follow=dict(active=False), thermal_stop=False, fault_latched=False,
                 heartbeat_lost=False, cartesian=cart,
                 follow_settings=dict(velocity=30, acceleration=10, output_limit=500,
                                      gripper_output_limit=150, gripper_contact=True),
                 applied_output_caps=dict.fromkeys(bridge.JOINTS, 200))
    calls = []
    fake = SimpleNamespace(state=state, calls=calls, cart=cart, reject=False)

    def api(path, body=None):
        calls.append((path, body))
        if body is None:
            assert path == "/manual/status?owner=" + OWNER
        else:
            assert path == "/manual/command" and body["owner"] == OWNER
            if body["action"] == "cartesian_stage":
                cart.update(staged_request_id=body["payload"]["request_id"], staged_id="route")
                if fake.reject:
                    cart["stage_error"] = "uncertified"
        return state
    monkeypatch.setattr(bridge, "request", api)
    return fake


def issue(motor):
    return motor.issue([.1, 0, 0, -.1, 0], [.08]*5, deadline=time.monotonic()+1)


def test_dashboard_only_reads_and_default_adapter_cannot_write(lab):
    assert bridge.Monitor(OWNER).telemetry()["angles"] == [0.]*6
    with pytest.raises(RuntimeError):
        issue(bridge.MotorBridge(OWNER))
    assert lab.calls == [("/manual/status?owner="+OWNER, None)]


@pytest.mark.parametrize("failure", ["thermal_stop", "fault_latched", "heartbeat_lost", "moving", "demo"])
def test_blocked_before_observation(lab, failure):
    lab.state[failure] = True
    with pytest.raises(RuntimeError):
        issue(bridge.MotorBridge(OWNER, output=True))
    assert len(lab.calls) == 1


def test_certified_step_retains_jaw_and_never_increases_outputs(lab):
    motor = bridge.MotorBridge(OWNER, output=True)
    issue(motor)
    bodies = [b for _, b in lab.calls if b]
    assert [b["action"] for b in bodies] == ["cartesian_observe", "cartesian_stage", "apply_cartesian"]
    assert bodies[1]["payload"]["waypoints"][1] == pytest.approx([.008, 0, 0, -.008, 0, .22])
    payload = bodies[2]["payload"]
    assert payload["plan_id"] == "route" and payload["output_limit"] == 200
    assert payload["acceleration"] == 100 and payload["velocity"] == 30
    assert lab.state["follow_settings"]["acceleration"] == 10
    assert payload["gripper_output_limit"] == 150 and "approve_output" not in payload
    motor.hold()
    assert lab.calls[-1][1]["action"] == "cancel"
    with pytest.raises(RuntimeError, match="stopped"):
        issue(motor)


def test_reject_stale_conflicting_and_uncertified(lab):
    motor = bridge.MotorBridge(OWNER, output=True)
    with pytest.raises(TimeoutError):
        motor.issue([0]*5, [.08]*5, deadline=time.monotonic()-1)
    assert not lab.calls
    lab.cart["visual"]["enabled"] = True
    with pytest.raises(RuntimeError):
        issue(motor)
    lab.cart["visual"]["enabled"] = False
    lab.reject = True
    with pytest.raises(RuntimeError, match="uncertified"):
        issue(motor)
    assert not any(b and b["action"] == "apply_cartesian" for _, b in lab.calls)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 20])
def test_calibrated_travel_and_finite_values(bad):
    with pytest.raises(ValueError):
        bridge.joint_target([0]*6, [bad]*5, [.1]*5, [[-1, 1]]*6)


def test_detection_and_loss():
    cv2 = pytest.importorskip("cv2")
    from scripts.bouncing.cameras import detect
    frame = np.zeros((480, 640, 3), np.uint8)
    cv2.ellipse(frame, (300, 360), (120, 35), 0, 0, 360, (0, 0, 220), -1)
    assert detect(frame, "orange", (300, 360, 20)) is None
    cv2.circle(frame, (120, 100), 15, (0, 110, 250), -1)
    assert detect(frame, "orange") == pytest.approx([120, 100, 15], abs=1)
    assert detect(frame, "white") is None
    cv2.circle(frame, (400, 100), 10, (245, 245, 245), -1)
    assert detect(frame, "white") == pytest.approx([400, 100, 10], abs=1)


def test_capture_order_color_channels_and_age(tmp_path):
    pytest.importorskip("cv2")
    from scripts.bouncing.cameras import Camera, save_pair
    pair = [Camera(1), Camera(0)]
    for i, cam in enumerate(pair):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[:, :, i] = 255
        cam.latest = (dict(stamp=time.monotonic()), frame)
    result = save_pair(pair, "held", tmp_path)
    data = np.load(result["file"], allow_pickle=False)
    assert data[:, 0, 0].tolist() == [[0, 0, 255], [0, 255, 0]]
    pair[0].latest[0]["stamp"] -= 1
    with pytest.raises(ValueError, match="fresh"):
        save_pair(pair, "held", tmp_path)
