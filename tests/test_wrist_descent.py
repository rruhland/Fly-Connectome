"""CL1866. Verify data boundaries, all saved results and conditional denominators."""
from copy import deepcopy
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import wrist_descent as eye, wrist_descent_score as score
from scripts.continual import wrist_descent_early as early, wrist_descent_audit as audit

ROOT = Path("artifacts/cl1866_wrist_descent")


def load(name):
    return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))


def record(i):
    path = Path("artifacts/cl1863_arc_choice/landing")/f"active-{i}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))[0]


def waiting():
    return [eye.Pair(t+.012, t, (310., 130., 18.), (314., 395., 75.), t+.004, (280., 175., 21.))
            for t in (.01, .042, .074, .106, .138)]


def test_scale_and_ballistic_projection_at_distinct_exposures():
    assert eye.project(2., 0.) == pytest.approx(2.)
    assert eye.project(2., -.2) == 0.
    assert eye.project(eye.project(1.5, .021), -.021) == pytest.approx(1.5)
    np.testing.assert_array_equal(eye.relative((5., 1., 99.), (3., 2., 2.)), [1., -.5])
    with pytest.raises(ValueError):
        eye.project(-.3, 0.)


def test_historical_lock_is_required_and_not_replaced_by_final_image():
    rows = waiting()
    args = .196, .176, (305., 160., 20.), .19
    assert eye.prepare(rows[:-1], *args) == (None, "no_lock")
    c, status = eye.prepare(rows, *args)
    assert status == "ready" and c.side_rest == rows[-1].side
    assert c.wrist_rest == rows[-1].wrist and c.prior == ()
    assert eye.predict(c)[0] == 0.
    assert eye.prepare(rows, *args[:-1], rows[-1].wrist_at) == (None, "repeat")
    assert eye.prepare(rows, .28, .26, args[2], .19) == (None, "stale")
    assert eye.prepare(rows, .196, .176, None, .19) == (None, "missing")


def test_bad_exposure_clocks_and_invalid_marks():
    with pytest.raises(ValueError):
        eye.prepare(waiting(), .196, .176, (305., 160., 20.), .201)
    with pytest.raises(ValueError):
        eye.prepare(waiting()[::-1], .196, .176, (305., 160., 20.), .19)
    with pytest.raises(ValueError):
        eye.mark((0., np.nan, 23.))


@pytest.mark.parametrize("reader,event", [(early.first, "evidence"), (score.extract, "allowed")])
def test_given_fixed_opportunity_final_wrist_and_future_cannot_change_prediction(reader, event):
    frames = record(4)["detections"]
    expected, position, *_ = reader(frames)
    j = next(j for j, d in enumerate(frames) if d["gate"][event])
    short = deepcopy(frames[:j+1])
    assert reader(short)[0] == expected
    for frame in short:
        frame["gate"].pop("verified")
        frame["gate"].pop("continuity")
    short[-1]["wrist"]["ball"] = [30., 80., 33.]
    current, new_target, *_ = reader(short)
    assert current == expected and position != new_target
    assert all(t < current.wrist_at for t, _ in current.prior)
    short[-1]["wrist"]["ball"] = None
    assert reader(short)[:2] == (expected, None)
    assert eye.mismatch(eye.predict(current), None) is None


def test_no_clock_origin_feature_or_timely_replay_after_late_missing_target():
    frames = record(4)["detections"]
    initial = early.first(frames)[0]
    changed = replace(initial, side_at=initial.side_at+2., wrist_at=initial.wrist_at+2.,
                      prior=tuple((t+2., p) for t, p in initial.prior))
    w = np.asarray(load("results")["weights"]["prior"])
    np.testing.assert_allclose(eye.predict(initial, w), eye.predict(changed, w), atol=1e-12)
    j = next(j for j, d in enumerate(frames) if d["gate"]["evidence"])
    frames[j]["wrist"]["ball"] = None
    assert early.first(frames)[1] is None


def test_missing_earlier_frame_is_not_claimed_as_rejection():
    c, target, *_ = early.first(record(4)["detections"])
    x = replace(c, prior=())
    observed = eye.relative(target, c.wrist_rest)
    checks, clocks = early.agreement(x, observed, .2, .1)
    assert checks["early"] and not clocks["preceding"]
    assert checks["support"] is checks["history"] is checks["local_history"] is None


def test_side_only_horizontal_shift_is_invisible_to_first_predictor():
    c, target, *_ = score.extract(record(4)["detections"])
    w = np.asarray(load("results")["weights"]["prior"])
    observed = eye.relative(target, c.wrist_rest)
    raw = eye.mismatch(eye.predict(c, w), observed)
    changed = score.shifts(c, observed, w)
    assert changed["side"]["left"] == changed["side"]["right"] == raw
    assert all(e > .5 for e in changed["wrist"].values())


def test_camera_calibration_uses_only_earlier_verified_examples():
    cases = [r for r in score.load(set()) if r[0] == "practice"]
    examples = [score.extract(c[3]) for c in cases]
    original, support = score.models(examples)
    assert support == [5, 22, 44]
    hidden = [(c, (1., 2., 3.) if not gate["verified"] else p, gate, status)
              for c, p, gate, status in examples]
    same, _ = score.models(hidden)
    for k in original:
        np.testing.assert_array_equal(original[k], same[k])


def test_diagnostic_disagreement_under_existing_guards():
    result = load("results")["summary"]
    assert result["learned"] and not result["identity"]
    assert result["critical"]["results"]["prior"]["within"] == 3
    assert result["critical"]["whole_read"] == result["panels"]["hold"]["opportunities"] == 0
    assert result["rendered"]["negative"]["results"]["prior"]["within"] == 16
    before = load("early")["summary"]
    assert before["critical"]["results"]["early"]["within"] == 0
    assert before["critical"]["results"]["frozen"]["within"] == 5
    frozen = load("audit")["frozen"]
    assert frozen["critical"]["early"]["whole"] == 5
    assert frozen["negative"]["early"]["within"] == 133
    assert frozen["negative"]["history"]["within"] == 39


def test_rotation_count_and_shared_coverage_controls():
    data = load("audit")
    assert len(data["pairs"]) == 176
    for r in data["calibration"]["prior"].values():
        assert len(r["rotated"]) == 43
        assert r["actual"] < min(r["rotated"])
    for group in ("critical", "negative", "transfer", "hold"):
        d = data["frozen"][group]
        assert d["support"]["n"] == d["history"]["n"] == d["local_history"]["n"]
        assert d["support"]["within"] >= d["history"]["within"]


@pytest.mark.parametrize("artifact,module", [("results", score), ("early", early), ("audit", audit)])
def test_all_input_pins_and_full_read_only_reproduction(artifact, module):
    d = load(artifact)
    for p, h in d["pins"].items():
        assert not Path(p).is_absolute() and ".." not in Path(p).parts
        assert score.digest(Path(p)) == h
    repeated = json.loads(json.dumps(module.run(), default=lambda x: x.tolist(), allow_nan=False))
    assert d.pop("cpu") > 0 and repeated.pop("cpu") > 0
    assert repeated == d


def test_actual_continuity_was_broken_at_side_clearance_on_all_five_misses():
    for i in (4, 5, 13, 20, 23):
        r = record(i)
        assert not any(q["started"] for q in r["trace"])
        later, target, gate, _ = score.extract(r["detections"])
        _, _, earlier, _ = early.first(r["detections"])
        assert gate["allowed"] and not gate["verified"]
        assert [v["broken"] for v in gate["continuity"]] == [False, True]
        assert abs(eye.relative(target, later.wrist_rest)[0]) > 1.25
        assert later.wrist_at-later.prior[-1][0] <= .085
        assert gate["read"] < r["contacts"][0]["time"] < gate["read"]+1./30
        assert earlier+1./30 < r["contacts"][0]["time"]


def test_earlier_is_conditional_on_marks_and_can_coincide_with_clearance():
    initial = load("early")
    later = load("results")
    exposures = [(x, y) for x, y in zip(later["rows"], initial["rows"][:len(later["rows"])], strict=True)
                 if x["panel"] in score.TRANSFER]
    assert len(exposures) == 48
    assert all(x["seed"] == y["seed"] and x["read"] >= y["read"] for x, y in exposures)
    assert sum(x["read"] > y["read"] for x, y in exposures) == 41
    assert sum(x["read"] > y["read"] and x["verified"] for x, y in exposures) == 34


def test_different_film_prefixes_can_still_yield_an_in_tolerance_negative():
    data = load("audit")
    both = [r for r in data["pairs"] if r["available"]]
    assert len(both) == 147
    assert all(not r["same_prefix"] and not r["same_both"] for r in both)
    for scene in ("contrast", "slower"):
        entry = data["frozen"]["challenge"][scene]
        assert entry["hidden"]["early"]["separated"] == 0
        assert entry["swap10"]["early"]["separated"] == 0
