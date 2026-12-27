"""Offline numeric reader coverage and portability on synthetic evidence only."""
from io import BytesIO
import json
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import desk_evidence_check as check
from scripts.continual import desk_evidence_offline as review


def example():
    stamps = [-.25, -.22, -.19, -.16, -.13, -.085, -.055, -.025, .01, .04, .07]
    marks = [[300, 100, 20]]*5 + [[300, 110, 20], [300, 126, 20], [300, 145, 20],
                                 [300, 172, 30], [300, 202, 30], None]
    return dict(version=3, active=0., summary=dict(demo=False), survey=dict(blade=[300, 375, 80]),
                samples=[dict(stamp=t, sampled=t+.025) for t in stamps],
                marks=[[[300, 375], ball, None] for ball in marks])


def test_measured_center_excludes_current_observation_from_forecasts():
    d = example()
    first, second, blank = check.review(d)["events"]
    assert first["kind"] == second["kind"] == "large"
    assert first["all_marks"] == first["exclude_large"]
    assert not first["repeated_radius"] and second["repeated_radius"]
    assert second["all_marks"]["distance_radii"] != second["exclude_large"]["distance_radii"]
    assert blank["all_marks"] == blank["exclude_large"] == dict(gate="descent")
    assert blank["kind"] == "missing"
    d["marks"][-1][1] = [300, 215, 20]
    assert check.review(d)["events"] == [first, second]


def test_reference_and_timing_warnings():
    d = example()
    d["marks"][0][1] = [300, 120, 20]
    d["samples"][-1]["sampled"] = .078
    report = check.review(d)
    assert report["status"] == "moving reference"
    assert not report["events"][-1]["timing"]
    for i in range(5):
        d["marks"][i][1] = None
    assert check.review(d) == dict(status="no reference", missing=1, events=[], active_samples=4)


def test_activation_and_batched_marks_do_not_create_extra_lead():
    d = example()
    d["marks"][-4][1] = None
    d["samples"][-3]["sampled"] = d["samples"][-2]["sampled"]
    start, x, y, _ = check.review(d)["events"]
    assert start["read_ms"] == 0. and not start["timing"]
    assert x["read_ms"] == y["read_ms"] and x["age_ms"] > y["age_ms"]


def test_bad_clock_demo_and_invalid_numbers_are_not_graded(tmp_path):
    d = example()
    for target, field, v in ((d["summary"], "demo", True), (d, "active", None),
                             (d["samples"][3], "sampled", -.4), (d["marks"][0][1], 2, float("nan"))):
        original = target[field]
        target[field] = v
        with pytest.raises(ValueError):
            check.review(d)
        target[field] = original
    file = tmp_path / "invalid.json"
    file.write_text("false")
    assert check.read(file) == dict(skipped=True)
    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps(d))
    assert check.read(valid) == check.review(d)
    pointer = tmp_path / "link.json"
    pointer.symlink_to(valid)
    assert check.read(pointer) == dict(skipped=True)


def test_reference_descent_applies_actual_stamp_spacing():
    frames, _ = check.reader.parse(example())
    assert check.forecast(frames[:1], frames[-1], 20)["gate"] == "too few detections"
    assert check.forecast(frames[:2], frames[2], 20)["gate"] == "no descent"
    assert check.forecast(frames[:2], frames[-1], 20)["gate"] == "spacing"


def test_archived_interventions_and_masks():
    data, simulated = review.compute()
    assert data == json.loads(review.RESULT.read_bytes())
    assert review.package(simulated) == review.PACKAGE.read_bytes()
    assert sum(d["status"] == "unlaunched" for d in data["panel"]) == 4
    events = [e for d in data["panel"] for e in d.get("events", []) if e["kind"] == "missing"]
    assert sum(e["intervention"] for e in events) == 6
    eligible = [e for e in events if e["timing"] and e["all_marks"]["gate"] == "descent"]
    assert len(eligible) == 19
    assert sum(e["cause"] == "omitted" for e in eligible) == 11


def test_isolated_package_does_not_print_inputs(tmp_path):
    with ZipFile(review.PACKAGE) as z:
        assert set(z.namelist()) == {"START.md", "review.pyz", "simulated.json"}
        with ZipFile(BytesIO(z.read("review.pyz"))) as app:
            assert set(app.namelist()) == {"ready_optical_check.py", "__main__.py"}
        for file in ("review.pyz", "simulated.json"):
            (tmp_path / file).write_bytes(z.read(file))
    cmd = [sys.executable, "-I", "-B", str(tmp_path / "review.pyz"), str(tmp_path), "--json"]
    text = subprocess.check_output(cmd, text=True)
    records = json.loads(text)["reports"]
    assert len(records) == 1 and records[0]["missing"] == 2
    assert str(tmp_path) not in text and "simulated.json" not in text
    (tmp_path / "bad.json").write_text('{"version":3}')
    outcome = subprocess.run(cmd, text=True, capture_output=True)
    assert outcome.returncode == 1 and json.loads(outcome.stdout)["reports"][0] == dict(skipped=True)
