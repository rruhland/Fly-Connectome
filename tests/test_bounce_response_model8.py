import json

import numpy as np
import pytest

from scripts.bouncing.response_model8 import compare, fit, feedback


class LinearArm:
    @staticmethod
    def pose(q):
        out = np.zeros((len(q), 3))
        out[:, 2] = -.3 * q[:, 2]
        return out


def synthetic():
    exchanges = []
    for i in range(15):
        stamp = 1 + i / 30
        q = [0., 0., -.02 * min(1, max(0, (i - 1) / 3)), 0., 0.]
        exchanges.append(dict(sampled=stamp, ack=stamp + .008, q=q,
                              issued=[0., 0., -.02, 0., 0.],
                              ref=[0., 0., -.02 if i else 0., 0., 0.]))
    return dict(speed_deg_s=100, acceleration_raw=100, active=1., exchanges=exchanges,
                drive=dict(requested_caps_raw=[400] * 5),
                summary=dict(demo=False, motion=dict(crossing=dict(crossing_ms=85, variation_ms=25))))


def test_held_out_recordings_excluded_even_when_pose_changes(tmp_path):
    folder = tmp_path / "drops"
    folder.mkdir()
    d = synthetic()
    (folder / "a.json").write_text(json.dumps(d))
    model = fit(tmp_path)
    d["lateral7"] = dict(tip=1)
    d["exchanges"][3]["q"][2] = .1
    (folder / "b.json").write_text(json.dumps(d))
    np.testing.assert_array_equal(model, fit(tmp_path))
    assert model[1].max() > 0


def test_matched_predictions_and_no_future_leakage():
    d = synthetic()
    model = np.tile(np.linspace(.25, 1., 9), (3, 1))
    u = np.zeros((15, 5))
    u[0, 2] = np.degrees(-.02)
    result = compare(model, d, u, LinearArm(), (290, 390))
    assert result["fitted"] == result["proposed"]
    assert result["proposed"]["first_mm_s"] > 0
    # A change after 200 ms must not affect the opening. It should reverse
    # the response in the return window, without touching the recorded one.
    u[6, 2] = -u[0, 2]
    changed = compare(model, d, u, LinearArm(), (290, 390))
    assert changed["proposed"]["first_mm_s"] == result["proposed"]["first_mm_s"]
    assert changed["proposed"]["return_mm_s"] < 0
    assert changed["measured"] == result["measured"]
    assert compare(model, d, u, LinearArm(), (450, 520))["proposed"]["return_mm_s"] is None
    with pytest.raises(ValueError):
        compare(model, d, u[:-1], LinearArm())


def test_feedback_uses_only_prior_acknowledged_steps_and_rounds_to_ticks():
    d = synthetic()
    model = np.tile(np.linspace(.25, 1., 9), (3, 1))
    read = feedback(model, d)
    u = np.zeros((15, 5))
    u[0, 2] = -2.
    np.testing.assert_array_equal(read([]), np.zeros(3))
    assert read(u[:3])[1] < 0
    assert read(u[:3])[1] < feedback(model, d, delay_ms=20.)(u[:3])[1]
    ticks = read(u[:3])*4095/(2*np.pi)
    np.testing.assert_allclose(ticks, np.rint(ticks))
    d["exchanges"][2]["q"] = [4.]*5
    np.testing.assert_array_equal(read(u[:3]), feedback(model,d)(u[:3]))
