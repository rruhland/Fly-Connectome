"""Tests for CL2084. Simulation only."""
import json

import numpy as np
import pytest

from scripts.continual import blade_clock84 as model, blade_clock84_audit as audit
from scripts.continual import blade_clock84_replay as replay


def test_independent_impulse_convolution():
    durations = np.array([.033, .003, .012, .027, .111, .14, .40])
    speed = np.array([.12, .14, -.056, -.18, 0., .10, 0.])
    t = np.cumsum(durations)
    ages = np.maximum(0, t[:, None] - (t - durations)[None, :])
    w, decay = audit.source.camera.oscillator()
    basis = -.33 * np.exp(-decay*ages) * np.sin(w*ages) / w
    displacement = basis @ np.diff(speed, prepend=0.)
    actual = model.motion("desk_pitch", speed, durations)
    np.testing.assert_allclose(actual[:, 0], displacement, atol=1.e-14, rtol=0)
    np.testing.assert_allclose(np.sin(actual[:, 2]) * .220, displacement, atol=1.e-14, rtol=0)
    assert actual[4, 0] != 0.  # movement while the base stops


@pytest.mark.parametrize("name", model.NAMES)
def test_split_elapsed_and_rest(name):
    t = np.array([.0075, .0165, .013, .024, .139, .051, .12])
    speed = np.array([.11, .13, .05, -.15, -.025, 0., 0.])
    undersampled = model.motion(name, speed, t)
    fine = model.motion(name, np.repeat(speed, 9), np.repeat(t/9., 9))[8::9]
    np.testing.assert_allclose(fine, undersampled, atol=1.e-13, rtol=0)
    assert not model.motion(name, np.zeros_like(speed), t)[:, :3].any()


def test_center_pitch_and_attached_camera():
    t = np.arange(31)*.01
    normal = np.stack([t*0., -np.sin(t), np.cos(t)], axis=1)
    b = np.stack([t*0., t*.03, t*.12], axis=1)

    def trajectory(role):
        return model.frame(b, normal, model.motion(role, np.full(len(t), .12), .01))

    face, rotation, hand, axes = trajectory("strong")
    alone, blade, grip, fixed = trajectory("blade_only")
    np.testing.assert_array_equal(face, alone)
    np.testing.assert_array_equal(blade, rotation)
    np.testing.assert_array_equal(hand, face)
    np.testing.assert_array_equal(axes, rotation)
    np.testing.assert_array_equal(grip, b)
    np.testing.assert_allclose(face - .220*rotation[:, :, 1], b - .220*fixed[:, :, 1], atol=1.e-14)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1.e-14)
    shifted, flat, *_ = trajectory("desk_shift")
    pitched, turned, *_ = trajectory("desk_pitch")
    np.testing.assert_array_equal(shifted, pitched)
    assert abs(flat-turned).max() > .001


def test_invalid_geometry():
    for v, dt in [([np.nan], .1), ([0.], -.01), ([0.], np.inf), ([1000.], .010)]:
        with pytest.raises(ValueError):
            model.motion("strong", v, dt)
    with pytest.raises(ValueError):
        model.frame([[0., 0., 0.]], [[0., 1., 0.]], [[0., 0., 0., 1.]])


def test_first_and_last_fixed_flights():
    selection = replay.sources()
    with np.load(replay.grid.ROOT / "fit.npz") as data:
        ix = selection["chosen"]
        candidates = data["candidates"][ix]
        incoming = data["incoming"][ix]
        old = data["measurements"][ix][:, :, [replay.grid.OBS.index(k) for k in replay.FIELDS]]
    obs = replay.grid.observations()
    for idx in (0, 7):
        frames, q = obs[51+idx]
        args = candidates, frames, q, incoming[:, idx]
        fresh = replay.score(*args, "legacy")
        np.testing.assert_allclose(fresh, old[:, idx], atol=1.e-10, rtol=0)
        np.testing.assert_array_equal(replay.score(*args, "strong"), replay.score(*args, "blade_only"))
        assert not np.array_equal(replay.score(*args, "strong"), replay.score(*args, "rigid"))


def test_independent_pose_conversion_matches_contact_samples():
    sel = replay.sources()
    i = sel["best"]
    with np.load(replay.grid.ROOT / "fit.npz") as data:
        params = replay.grid.parameters(data["candidates"][[i]], *data["incoming"][[i], 0].transpose(1, 0, 2))
    q = replay.grid.observations()[52][1]
    rigid = replay.play(params, q, "rigid")[0]
    expected = replay.play(params, q, "desk_pitch")[0]
    c = replay.C
    face, basis, *_ = audit.resolved("desk_pitch", rigid[:, c.FACE], rigid[:, c.NORMAL], rigid[:, c.TIME])
    np.testing.assert_allclose(face, expected[:, c.FACE], atol=1.e-14, rtol=0)
    np.testing.assert_allclose(basis[:, :, 2], expected[:, c.NORMAL], atol=1.e-14, rtol=0)


def test_optical_support():
    x = audit.optics()
    assert sum(x["support"]["count"]) == 174
    assert sum(x["support"]["held_pairs"]) == 31
    assert sum(x["support"]["quiet_pairs"]) == 4
    a = x["differences"]["strong_blade_only"]
    assert a["side_y"]["peak"] == 0 and a["side_chord"]["peak"] == 0
    assert a["wrist_y"]["after_age_ambiguity"] > 100
    assert x["differences"]["rigid_strong"]["wrist_y"]["peak"] < 1.e-10
    assert x["differences"]["rigid_strong"]["wrist_background"]["peak"] > 10


def test_spin_and_repeat():
    a, b = audit.ambiguity()["cases"]
    np.testing.assert_allclose(a["outgoing"], b["outgoing"], atol=1.e-12)
    assert abs(b["normal_delta"][0]) > 1.9 * abs(a["normal_delta"][0])
    assert abs(b["tangent_delta"][0]) > .060
    trial = json.loads((model.ROOT / "optical.json").read_bytes())
    assert trial["shapes"] == [7, 4099, 8, 6]
    assert not any(m["passed"] for m in trial["models"].values())
