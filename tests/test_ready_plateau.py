"""Read-only tools for recorded pauses within an activated numeric drop."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.continual import ready_plateau as tool
from scripts.continual import ready_plateau_score as study


def test_relative_trace_and_elapsed_time_are_private():
    record = study.example()
    result = tool.inspect(record)
    p = result["exact"]
    assert p["marks"] == 5 and p["vertical_mm"] == p["return_mm"] == 4
    assert p["omit_min_mm"] == 2 and p["half_pixel_mm"] == 3
    assert p["up_mm"] == [0., 2., 4., 2., 0.]
    assert p["span_ms"] == pytest.approx(400/3)
    assert min(p["face_ms"]) > p["start_ms"]+100
    assert max(p["face_ms"]) < p["end_ms"]
    # Translating all absolute coordinates leaves the same report.
    for m in record["marks"]:
        m[0][0] += 12
        m[0][1] -= 24
    for r in record["exchanges"]:
        for k in ("q", "ref", "issued"):
            r[k] = [v+.2 for v in r[k]] + [0.]
    assert result == tool.inspect(record)


def test_displacement_bound_uses_all_readings_and_joints():
    record = study.example()
    for i, e in enumerate(record["exchanges"]):
        e["q"][4] = (i % 2)*tool.TICK
    result = tool.inspect(record)
    assert result["exact"] is None and result["one_count"]["vertical_mm"] == 4
    for i, e in enumerate(record["exchanges"]):
        e["q"][0] = i*tool.TICK
    assert tool.inspect(record)["one_count"] is None
    record = study.example()
    for i, e in enumerate(record["exchanges"]):
        e["issued"] = [(i+1)*tool.TICK, *e["issued"][1:]]
        e["ref"] = [i*tool.TICK, *e["ref"][1:]]
    assert tool.inspect(record)["exact"] is None


@pytest.mark.parametrize("change", ("late", "verified_gap", "substitution", "ref", "q", "issued"))
def test_breaks_in_evidence_split_the_run(change):
    record = study.example()
    r = record["exchanges"][6]
    if change == "substitution":
        record["substitutions"] = [{"sampled": r["sampled"], "axes": [1]}]
    elif change in ("late", "verified_gap"):
        r[change] = True
    else:
        r[change] = [2.]*5
    assert tool.inspect(record)["exact"] is None


def test_no_apparent_motion_without_prior_action_and_response():
    record = study.example()
    for e in record["exchanges"]:
        e["q"] = [0.]*5
    assert tool.inspect(record)["exact"] is None
    record = study.example()
    for e in record["exchanges"]:
        e["issued"] = e["ref"] = [0.]*5
    assert tool.inspect(record)["exact"] is None


def test_terminal_is_one_measured_endpoint():
    d = study.example()
    d["terminal_feedback"] = d["exchanges"].pop()
    del d["terminal_feedback"]["issued"]
    assert tool.inspect(d)["exact"]["marks"] == 5
    del d["terminal_feedback"]
    assert tool.inspect(d)["exact"]["marks"] == 4


def test_registration_warp_appears_only_in_diagnostic():
    d = study.example()
    for i, transform in enumerate(d["table_transforms"]):
        transform[1] = [[1, 0, i], [0, 1, 0], [0, 0, 1]]
    row = tool.inspect(d)["exact"]
    assert row["map_px"] == 4 and row["vertical_mm"] == 4
    del d["table_transforms"]
    assert tool.inspect(d)["exact"]["map_px"] is None


def test_unavailable_or_missing_marks_break_continuity():
    for bad in ("transform", "processing", "absent"):
        d = study.example()
        if bad == "transform":
            d["table_transforms"][8][1] = None
        elif bad == "processing":
            d["table_processing"][8][1] += 5
        else:
            d["marks"][8][0] = None
        assert tool.inspect(d)["exact"]["marks"] == 2
    d = study.example()
    d["samples"][4]["stamp"] = d["samples"][3]["stamp"]
    with pytest.raises(ValueError):
        tool.inspect(d)
    d = study.example()
    d["exchanges"][2]["q"][0] = float("nan")
    with pytest.raises(ValueError):
        tool.inspect(d)


def test_timing_bound_and_export_audit():
    d = json.loads(gzip.decompress((study.ROOT/"results.json.gz").read_bytes()))
    assert len(d["rows"]) == 96
    assert sum(r["measured"] is None for r in d["rows"]) == 4
    r = study.summary(d["rows"])
    assert (r["exact"]["n"], r["one_count"]["n"]) == (18, 27)
    assert r["exact"]["outside"] == r["one_count"]["outside"] == 0
    assert r["short_60"]["outside"] == 8 and r["fixed_40"]["outside"] == 26
    assert r["exact"]["true"]["maximum"] < .50
    assert [e["attempt"] for e in d["desk"] if e["pitch"]["coverage"]] == [52]
    assert d["sensitivity"] == study.sensitivity()
    assert d["sensitivity"]["static"]["half_pixel_mm"][-1] == 0
    assert d["sensitivity"]["moving"]["clean"]["vertical_mm"] == 2
    for key, digest in d["pins"].items():
        if not key.startswith(study.GIT):
            assert sha256(Path(key).read_bytes()).hexdigest() == digest


def test_standalone_archive():
    study.bundle(False)


def test_a_moving_camera_can_mimic_a_reversal_exactly():
    d = study.example()
    original = tool.inspect(d)
    # A stationary center at 290 with this residual camera shift yields
    # the very same observations even with nominal identity registrations.
    for mark, offset in zip(d["marks"][6:], [0, -2, -4, -2, 0], strict=True):
        mark[0][1] = 290 + offset
    moved = tool.inspect(d)
    assert moved == original and moved["exact"]["return_mm"] == 4
    assert moved["exact"]["map_px"] == 0


def test_gap_breaks_the_encoder_run():
    d = study.example()
    d["exchanges"].pop(6)
    assert tool.inspect(d)["exact"] is None
    d = study.example()
    d["summary"]["demo"] = True
    with pytest.raises(ValueError):
        tool.inspect(d)
