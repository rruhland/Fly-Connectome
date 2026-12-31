"""CL1996. Fast window geometry, timing gates and proof checks."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import rival_crop as crop, rival_crop_native as run, rival_crop_score as score


def rectangle(x, y, w=42, h=6):
    rgb = np.full((192, 192, 3), 210, np.uint8)
    rgb[y:y+h, x:x+w] = (40, 40, 40)
    return rgb


def test_original_coordinates_and_precision():
    pytest.importorskip("cv2")
    tile = rectangle(75, 30)
    rgb = np.full((480, 640, 3), 210, np.uint8)
    rgb[:192, 224:416] = tile
    assert crop.inclination(tile) == run.full.rival_rgb.inclination(rgb)
    assert crop.inclination(tile)[0] == 319.5
    with pytest.raises(ValueError):
        crop.inclination(rgb)


@pytest.mark.parametrize(("x", "y"), [(0, 36), (21, 0), (150, 38), (34, 186)])
def test_clipped_views_are_missing(x, y):
    pytest.importorskip("cv2")
    assert crop.inclination(rectangle(x, y)) is None


def test_ambiguous_views_are_missing():
    pytest.importorskip("cv2")
    tile = np.minimum(rectangle(75, 30), rectangle(70, 90))
    assert crop.inclination(tile) is None


@pytest.mark.parametrize(("width", "new"), [(0., 0.), (640., 192.)])
def test_view_portion(width, new):
    camera = SimpleNamespace(frustum_width=width, frustum_top=240., frustum_bottom=-240., frustum_center=.01)
    crop.window(camera)
    assert (camera.frustum_top, camera.frustum_bottom) == (240., 48.)
    assert camera.frustum_center == .01
    assert camera.frustum_width == new


def test_exposures_only_follow_recovery():
    game = {"requests": [{"tick": 20, "recovery": 32}, {"tick": 81, "recovery": 95}, {"tick": 110}]}
    assert run.schedule(game) == {36: 36, 38: 36, 100: 99}


def test_missing_side_displaces_prior_correct():
    pred = [dict(label=[1.], full=[1.], crop=None, low=True),
            dict(label=[-1.], full=[1.], crop=[-1.], low=False)]
    result = score.comparison(pred, "crop")
    assert result["gained"] == result["missing"] == result["displaced"] == 1
    assert result["low_correct"] == 0


def test_deadline_counts_misses_separately():
    frames = []
    for t, x in [(score.DEADLINE, None), (score.DEADLINE, [1]), (.04, [1])]:
        frames.append({"crop": dict(observation=x, cpu=t, wall=t, render_cpu=t,
                                    render_wall=t, detection_cpu=0., detection_wall=0.)})
    result = score.timing(frames, "crop")
    assert [result[k] for k in ("n", "valid", "on_time", "delivered")] == [3, 2, 2, 1]


def test_scoped_camera_restores_both_even_on_failure():
    from scripts.continual import rival_crop_optin as adapter
    before = (run.full.lens, run.full.rival_rgb.inclination)
    with pytest.raises(RuntimeError, match="Overlapping"):
        with adapter.enabled():
            assert (run.full.lens, run.full.rival_rgb.inclination) == (crop.lens, crop.inclination)
            with adapter.enabled():
                pytest.fail("Nested camera context")
    assert (run.full.lens, run.full.rival_rgb.inclination) == before


def test_clock_delay_sensitivity_uses_all_existing_inputs(monkeypatch):
    seen = []

    def check(ball, blade, *, latency):
        seen.append((ball, blade, latency))

    monkeypatch.setattr(score.previous.approach, "basis", check)
    record = dict(start=14, ball=list(range(8)))
    frames = [dict(tick=14, crop=dict(observation=-1, wall=.04)),
              dict(tick=16, crop=dict(observation=1, wall=.015))]
    score.predict(None, record, frames, "crop")
    score.predict(None, record, frames, "crop", deadline=True)
    assert seen == [(list(range(5)), [-1, None, 1, None, None], 2),
                    (list(range(5)), [None, None, 1, None, None], 2)]


def test_parity_fingerprint_omits_only_added_pins_and_costs():
    from scripts.continual import rival_crop_games as full
    g = dict(cpu=2, pins={"old": "ref"}, game=dict(points=[dict(times=3, actions=[[1., 0.]])]))
    before = full.identity(g)
    g["cpu"] = 5
    g["game"]["points"][0]["times"] = 6
    g["game"]["overhead"] = [2]
    g["camera_pins"] = {"new": "camera"}
    assert full.identity(g) == before
    g["game"]["points"][0]["actions"][0][1] = -0.
    assert full.identity(g) != before


@pytest.mark.parametrize(("phase", "n", "correct"), [
    ("pilot", 17, 15), ("practice", 159, 150), ("transfer", 113, 104),
])
def test_records_preserve_silhouettes_and_fixed_delay_forecasts(phase, n, correct):
    from scripts.continual import rival_crop_report as audit
    raw = audit.read(run.ROOT/f"{phase}-msaa.json")
    saved = audit.read(run.ROOT/f"{phase}-msaa-score.json")
    frames = [f for g in raw["games"] for f in g["frames"]]
    assert raw["plan"] == run.PLAN
    assert raw["full_samples"] == raw["crop_samples"] == 4
    assert raw["count"] == len(frames) == 2*n + (2 if phase == "transfer" else 0)
    assert [f["first"] for f in frames] == ["full", "crop"]*(len(frames)//2)
    assert score.optics(frames) == saved["optics"]
    assert saved["optics"]["exact_observations"] == len(frames)-(phase == "transfer")
    for k in ("full", "crop"):
        assert score.timing(frames, k) == saved[k]
    for k, row in saved["predictions"].items():
        assert score.comparison(saved["rows"], k) == row
    assert len(saved["rows"]) == n
    assert sum(r["full"] != r["crop"] for r in saved["rows"]) == (phase == "transfer")
    assert not saved["predictions"]["crop"]["displaced"]
    assert saved["predictions"]["crop"]["correct"] == correct


def test_unexpected_camera_exposure_order_fails():
    raw = dict(label="pilot", games=[dict(frames=[dict(first="crop")])]*4,
               count=4, plan=run.PLAN)
    with pytest.raises(ValueError, match="order"):
        score.summarize(raw)


def test_prior_clock_rejects_observations_after_decision_limit():
    with pytest.raises(ValueError, match="clock"):
        score.predict(None, {"start": 2}, [{"tick": 5}], "crop")


def test_terminal_frames_remain_in_timing_without_an_invented_label():
    from scripts.continual import rival_crop_report as audit
    raw = audit.read(run.ROOT/"transfer-msaa.json")
    saved = audit.read(run.ROOT/"transfer-msaa-score.json")
    terminal = [f for f in raw["games"][7]["frames"] if f["start"] == 1562]
    assert [f["tick"] for f in terminal] == [1562, 1564]
    assert not any(r["i"] == 7 and r["start"] == 1562 for r in saved["rows"])
    assert saved["crop"]["n"] == saved["full"]["n"] == 228


def test_transfer_retains_one_unmatched_reading():
    from scripts.continual import rival_crop_report as audit
    raw = audit.read(run.ROOT/"transfer-msaa.json")
    saved = audit.read(run.ROOT/"transfer-msaa-score.json")
    f, = [f for f in raw["games"][14]["frames"] if f["tick"] == 732]
    assert f["crop"]["observation"] is None
    assert f["full"]["observation"][0] < crop.LEFT
    row, = [r for r in saved["rows"] if r["i"] == 14 and r["start"] == 730]
    assert abs(row["crop"][0]-row["full"][0]) > .4
    assert np.sign(row["crop"][0]) == np.sign(row["full"][0])


def test_verified_application_and_archived_inputs():
    from scripts.continual import rival_crop_report as audit
    audit.games.plans()
    summary = audit.read(run.ROOT/"summary.json")
    app = summary["application"]
    assert audit.court() == app
    assert app["scores"] == [2, 2, 10, 16]
    assert [app[k] for k in ("games", "points", "controls", "samples")] == [4, 6, 3661, 60]
    assert sum(p["total_cpu"] for p in summary["panels"].values()) + (
        app["play_cpu"]+app["witness_cpu"]) == pytest.approx(summary["total_cpu"])
