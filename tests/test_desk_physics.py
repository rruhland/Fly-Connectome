"""CL1978 checks. No device, hidden evaluation data or new training sessions."""
import gzip
import json

import numpy as np
import pytest

from scripts.continual import desk_physics_challenge as study
from scripts.continual import desk_physics_motor as motor


def test_static_geometry_and_whole_arm_headroom():
    g = study.study.geometry()
    reach = g["reach"]
    assert np.linalg.norm(reach["center"]) < .07 and abs(reach["center"][2]) <= .025
    assert sum(reach["lever"]) > 1.1*sum(g["base"]["lever"])
    assert reach["torque"][1] < g["base"]["torque"][1] < 0.
    assert .8 < g["ratio"][0] < g["ratio"][1] < g["ratio"][2] == 1.
    p = study.drops.models()[0]
    np.testing.assert_allclose(p[0, :5], g["base"]["q"], atol=1.e-12)
    q = study.study.modify(p, "reach_loaded")
    np.testing.assert_allclose(q[0, :5], reach["q"])
    np.testing.assert_allclose(q[:, 121:124], p[:, 121:124], atol=1.e-12)
    np.testing.assert_allclose(q[:, 39:58:9], p[:, 39:58:9]*g["ratio"])


def test_material_changes_only_the_contact_law():
    original = study.drops.models()[0].copy()
    alt = study.study.modify(original, "elastic")
    np.testing.assert_allclose(alt[:, 109], original[:, 109]+.12)
    alt[:, 109] -= .12
    np.testing.assert_allclose(alt, original)
    for law in study.LAWS:
        value, damping, ratio = study.law_at(law, .62)
        assert (value-ratio)/(1.+ratio) == pytest.approx(.62)
        b = 2*damping
        assert np.log1p(-b*value)+b*value == pytest.approx(np.log1p(b)-b)
    assert study.law_at("both", .62)[1] == pytest.approx(.374, abs=.001)


def test_drift_only_learns_from_new_visible_samples():
    x, v, ok = np.ones((3, 5))
    a = motor.Drift(5)
    b = motor.Drift(5, "reverse")
    first = a.read(x, v, ok)
    assert np.all(first[:, 1] > 0.)
    np.testing.assert_array_equal(first, -b.read(x, v, ok))
    np.testing.assert_array_equal(first, a.read(x, -v, np.zeros(5)))
    assert not motor.Drift(5, "blind").read(x, v, ok).any()


def test_receipt_window_and_turns():
    generator = np.random.default_rng(197817)
    q = np.cumsum(generator.normal(size=(60, 5)), axis=0)
    m = study.axes(q)
    scores = [study.audit.motion(np.r_[0., axis][None, :, None])[0] for axis in q.T]
    np.testing.assert_allclose(m, np.array(scores).T, atol=1.e-7)


def test_pilot_replays():
    pilot = json.loads(gzip.decompress((study.ROOT/"pilot.json.gz").read_bytes()))
    for tag in ("desk", "broad"):
        for key, rows in pilot["rows"][tag].items():
            assert len(rows) == 192
            assert study.audit.summary(rows) == pilot["summary"][tag][key]
            assert study.study.pair(pilot["rows"][tag]["base"], rows) == pilot["paired"][tag][key]


def test_lateral_sensor_keeps_the_existing_public_motor():
    g = study.drops.draw(np.random.default_rng(197809), 10, 32, "desk")
    w, mode = study.screen.load("desk")
    rows = study.screen.train.play(g, np.ones_like(g.errors), w, mode, trace=True)
    assert rows == study.study.fast(g, study.study.weights("desk"))


def test_strict_scoring_and_misses():
    from scripts.continual import desk_physics_report as report
    data = report.read("proxy_constant")
    assert len(data["waits"]) == 8
    assert not any(w["false"] for w in data["waits"])
    for variant in data["rows"]:
        for tag, rows in data["rows"][variant].items():
            assert len(rows) == study.ROOMS*study.OFFERS
            assert [r["index"] for r in rows] == list(range(len(rows)))
            assert all(r["power"] >= r["strict"] for r in rows)
            assert all(r["active"] or (not r["power"] and not any(map(any, r["command"]))) for r in rows)
            for r in rows:
                if tag == "passive":
                    assert not r["power"]
                h = np.array(r["hits"]).reshape(-1, 7)
                assert study.audit.sequence(h) == r["all_power"]
    parts = report.shared_height(data["rows"])
    for groups in parts.values():
        assert sum(g["n"] for g in groups.values()) == study.ROOMS*study.OFFERS


def test_changed_camera_keeps_external_pose():
    original = study.cameras(0, "base", "proxy")
    changed = study.cameras(0, "reach_loaded", "proxy")
    old, new = original._streams[0], changed._streams[0]
    np.testing.assert_allclose(old.table.eye-new.table.eye, study.study.geometry()["reach"]["center"])
    np.testing.assert_allclose(old.table.axes, new.table.axes)
    assert old.rig.wrist_at == new.rig.wrist_at


def test_one_closed_loop_reissue():
    from scripts.continual import desk_physics_report as report
    case = report.read("proxy_constant")["rows"]["elastic"]["elastic_normal"]
    best = max(case, key=lambda r: r["power"])
    result = study.trial(best["index"], "elastic", "constant", "elastic_normal", "proxy")
    assert result == best
