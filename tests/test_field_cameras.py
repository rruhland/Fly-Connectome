"""CL1954. Timing, observability and nonlinear image checks."""
from dataclasses import fields, replace
import gzip
import json

import numpy as np
import pytest

from scripts.continual import field_cameras as sensor
from scripts.continual import field_cameras_score as study
from scripts.continual.field_receipts import Frame


def pose(z=.2, start=0.):
    a = np.zeros(26)
    a[0], a[11], a[14], a[19] = start, 1., z, 1.
    return a


def tick(i, *, point=None):
    row = pose() if point is None else point
    data = np.tile(row, (22, 1))
    fractions = np.sort(np.r_[np.arange(1, 21)/20, .21, .96])
    data[:, 0] = row[0]+(i+fractions)/30
    return data


def regular(**changes):
    profile = sensor.Camera(jitter_s=0., skip_probability=0., phase_s=0., noise_px=0.)
    return replace(profile, **changes)


@pytest.mark.parametrize("kwargs", [
    dict(phase_s=-.1), dict(shutter_s=.040, age_s=.010), dict(jitter_s=.032),
    dict(drop_probability=-.03), dict(gain=np.nan), dict(process_s=-.01),
    dict(samples=0), dict(quality=101), dict(phase_s=.032),
])
def test_camera_settings(kwargs):
    with pytest.raises(ValueError):
        sensor.Camera(**kwargs)


def test_input_sequence_and_detection_contract():
    c = sensor.Cameras()
    with pytest.raises(ValueError):
        c.step(tick(0))
    result = c.step(pose())
    assert isinstance(result, tuple)
    assert 10 <= len(result) <= 13
    assert c.blade is not None and 45 < c.blade[2] < 178
    assert all(type(r) is Frame and r.point is None and r.processed <= 0 for r in result)
    assert {v.name for v in fields(Frame)} == {
        "stamp", "processed", "face", "ball", "wrist", "wrist_stamp",
        "wrist_processed", "wrist_repeated", "point"}
    with pytest.raises(ValueError):
        c.step(tick(1))
    c.step(tick(0))
    with pytest.raises(ValueError):
        c.step(tick(0))
    with pytest.raises(ValueError):
        c.step(tick(1)[:-1])
    bad = tick(1)
    bad[7, 12] = np.nan
    with pytest.raises(ValueError):
        c.step(bad)


@pytest.mark.parametrize("mode", ["proxy", "mjpg"])
def test_prefix_and_hidden_metadata(mode):
    import cv2
    cv2.setNumThreads(1)
    regular_view = regular(period_s=.020, process_s=.002, age_s=.014, shutter_s=.020)
    a, b = [sensor.Cameras(seed=9, mode=mode, side=regular_view,
                           wrist=regular_view, warmup_s=.08) for _ in range(2)]
    for data in [pose()[None], tick(0), tick(1)]:
        changed = data.copy()
        changed[:, 1:6] = 999.
        changed[:, 15:18] = -1.
        changed[:, 19:] = 0.
        assert a.step(data) == b.step(changed)
        assert a.blade == b.blade
    data = tick(2)
    changed = data.copy()
    changed[:, 14] = .14
    assert a.step(data) != b.step(changed)


def test_buffered_and_delayed_processing():
    side = regular(process_s=.060, period_s=.012)
    wrist = regular(period_s=.050, process_s=.010)
    c = sensor.Cameras(side=side, wrist=wrist, warmup_s=0.)
    assert not c.step(pose()) and not c.step(tick(0))
    assert c.blade is None
    marked, seen = [], set()
    for i in range(1, 20):
        block = tick(i)
        frames = c.step(block)
        for f in frames:
            assert i/30 < f.processed <= block[-1, 0]
            assert f.stamp <= f.processed
            if f.wrist is not None:
                assert f.wrist_stamp <= f.wrist_processed <= block[-1, 0]
                assert -.050-1.e-12 <= f.stamp-f.wrist_stamp < .065
                assert f.wrist_repeated == (f.wrist_stamp in seen)
                seen.add(f.wrist_stamp)
            marked.append(f)
    assert any(f.wrist_repeated for f in marked) and len(marked) > 40
    np.testing.assert_allclose(np.diff([r.stamp for r in marked]), .012)


def test_stale_or_absent_wrist():
    side, wrist = regular(period_s=.009), regular(period_s=.500)
    cam = sensor.Cameras(side=side, wrist=wrist, warmup_s=0.)
    cam.step(pose())
    rows = [f for i in range(6) for f in cam.step(tick(i))]
    assert rows[0].wrist is not None
    assert all(f.wrist is None and f.wrist_stamp is None and not f.wrist_repeated
               for f in rows if f.stamp > .065)
    dark = regular(gain=.2)
    cams = sensor.Cameras(side=dark, wrist=dark)
    rows = cams.step(pose())
    assert rows and all(f.ball is None and f.wrist is None and f.face is None for f in rows)
    assert cams.blade is None
    blank = sensor.Cameras(side=regular(drop_probability=1.))
    assert not blank.step(pose()) and not blank.step(tick(0))


def test_exposure_never_depends_on_later_dense_positions():
    profile = regular(age_s=.018, shutter_s=.004, process_s=.001, phase_s=.029)
    a, b = [sensor.Cameras(side=profile, wrist=profile, warmup_s=0.) for _ in range(2)]
    assert a.step(pose()) == b.step(pose()) == ()
    data, changed = tick(0), tick(0)
    changed[changed[:, 0] > .0131, 14] = .04
    out = a.step(data)
    assert len(out) == 1 and out[0].stamp == .029
    assert out == b.step(changed)


def test_history_retention_and_time_shift():
    cfg = regular(age_s=.133, shutter_s=.01, process_s=.044, period_s=.04)
    a, b = [sensor.Cameras(side=cfg, wrist=cfg, warmup_s=.28) for _ in range(2)]
    a.step(pose())
    b.step(pose(start=1.))
    for i in range(80):
        left = a.step(tick(i))
        right = b.step(tick(i, point=pose(start=1.)))
        for u, v in zip(left, right, strict=True):
            np.testing.assert_allclose(u.ball, v.ball)
            assert v.stamp-u.stamp == pytest.approx(1.)
    assert len(a._history) < 200


def test_bend_and_wrist_projection():
    r = pose()
    r[6:9] = [.009, .004, .012]
    r[9:12] = sensor.optics.unit(np.array([.047, .030, 1.]))
    r[12:15] = [-.012, .013, .15]
    r[18] = .013
    physical = sensor.geometry(r)
    rig = replace(study.RIGS["moved"], blade_gain=1.)
    np.testing.assert_allclose(physical.rotation.T @ physical.rotation, np.eye(3), atol=1.e-14)
    np.testing.assert_allclose(rig.face(physical), r[6:9])
    a = sensor.Cameras(side=regular(), wrist=regular(), rig=rig)
    mark = a.step(r)[-1]
    # Compare analytical centers to perspective tangent-circle extrema.
    for cam, point in ((rig.table(), mark.ball), (rig.wrist(physical), mark.wrist)):
        rim = cam.sphere(r[12:15])
        center = .5*(rim.min(axis=0)+rim.max(axis=0))
        np.testing.assert_allclose(point[:2], center, atol=.05)
        assert point[2] == pytest.approx(np.max(np.linalg.norm(rim-center, axis=1)), abs=.05)
    boundary = rig.table().project(rig.face(physical) + .006*r[9:12]
                                   + sensor.optics.PADDLE * sensor.optics.CIRCLE @ physical.rotation[:, :2].T)
    np.testing.assert_allclose(a.blade[:2], .5*(boundary.min(axis=0)+boundary.max(axis=0)), atol=.08)


def test_radius_adjustment_does_not_move_center_or_trigger_on_pure_still():
    side = regular()
    a, b = (sensor.Cameras(side=c) for c in (side, replace(side, closing=0)))
    assert a.step(pose()) == b.step(pose())
    changed = False
    for i in range(5):
        block = tick(i)
        block[:, 14] -= .7*block[:, 0]
        for m, raw in zip(a.step(block), b.step(block), strict=True):
            assert m.ball[:2] == raw.ball[:2] and m.wrist == raw.wrist
            changed |= m.ball[2] > raw.ball[2]
    assert changed


def test_calibration_and_archive():
    report = json.loads((study.ROOT / "summary.json").read_bytes())
    assert study.dumps(study.desk()) == study.dumps(report["desk"])
    rows = json.loads(gzip.decompress((study.ROOT / "frames.json.gz").read_bytes()))
    assert len(rows) == 14
    for label in ("ordinary", "moved"):
        subset = [r for r in rows if r["view"] == label]
        assert subset[-1]["lane"] == "held"
        checked = study.compare(subset[:-1], "proxy")
        assert study.dumps(checked) == study.dumps(report["scores"][label]["moving"])


def test_mapped_gap_is_independent_of_noise_model():
    from scripts.continual.field_cameras_feedback import measured
    f = Frame(0., .005, (301., 360.), (308., 130., 23.), None, None, None, False, None)
    g = replace(f, stamp=.032, processed=.037, ball=(308., 150., 35.))
    signals = measured((301., 360., 90.), 23., f, g, 1/30)
    assert signals["blade"] == pytest.approx((210*.076/90, -20*.076/(90*.032)))
    assert signals["ball"][0] == pytest.approx(210*.020/23)
    assert signals["ball_center"][0]-signals["ball"][0] == pytest.approx(.006)
    assert signals["blade"][1] != signals["blade_read"][1]
    assert not measured((301., 360., 90.), 23., f, f, 1/30)
    assert not measured(None, 23., f, g, 1/30)
    assert not measured((301., 360., 90.), 23., f, replace(g, face=None), 1/30)


def test_feedback_cases():
    rows = json.loads(gzip.decompress((study.ROOT / "feedback.json.gz").read_bytes()))
    assert rows["eligible"] == rows["trials"] == 96
    for key, value in rows["conditions"].items():
        assert value["earlier"]+value["later"]+value["equal"]+value["missing"] == 96
        diffs = [np.abs(np.subtract(r["measured"][key], r["reference"])) for r in rows["records"]
                 if key in r["measured"]]
        np.testing.assert_allclose(np.mean(diffs, axis=0), value["mae"])


def test_independent_phase_clocks_and_cue_coverage():
    from scripts.continual.field_cameras_cues import evaluate
    bank = json.loads(gzip.decompress((study.ROOT / "pairs.json.gz").read_bytes()))["rows"]
    pairs = {(r["lane"], r["view"], r["phase"]): r for r in bank}
    assert len(pairs) == 42
    for (lane, view, phase), row in pairs.items():
        if phase != "A":
            continue
        second = pairs[(lane, view, "B")]
        assert second["times"] == row["times"] and second["first"] == row["first"]
        def stamps(item):
            return np.array([f["stamp"] for group in item["mjpg"]["batches"] for f in group])
        t, u = stamps(row), stamps(second)
        shared = min(len(t), len(u))
        np.testing.assert_allclose(u[:shared]-t[:shared], .016)
    data = evaluate()
    assert study.dumps(data) == (study.ROOT / "cues.json").read_bytes()
    for settings in data["scores"].values():
        for cue in settings["agreement"].values():
            count = sum(cue[k] for k in ("both_missing", "within_one", "mjpg_only", "proxy_only", "displaced"))
            assert count == 12
