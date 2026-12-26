"""Use the archived first two CL1442 livelier drops, no new simulations."""
import gzip
import json
from pathlib import Path

import pytest

from scripts.continual import pitch_bridge_audit as audit


def archive(g=0):
    folder = Path("artifacts/cl1442_renew_motion/cl1434/vision/local")
    with gzip.open(folder/f"part-{g}.json.gz") as f:
        return json.load(f)[:2]


def test_consecutive_from_second_contact():
    ok = dict(speed=.05001, rise=.045)
    slow = dict(speed=.05, rise=.10)
    low = dict(speed=.1, rise=.04499)
    assert audit.powered([]) == 0
    assert audit.powered([slow, ok, slow, ok]) == 1
    assert audit.powered([ok, low, ok]) == 0
    assert audit.powered([ok, low, ok], 40) == 2


def test_pair_order_and_setup():
    rows = archive()
    with pytest.raises(AssertionError):
        audit.check(rows[::-1], 0)
    with pytest.raises(AssertionError):
        audit.check(rows, 1)


def test_movement_uses_common_time_and_handles_inactive():
    a, b = archive(), archive()
    first = min(audit.interval(b[0]))
    b[0]["trace"][first]["started"] = False
    for v in b[1]["trace"]:
        v["started"] = False
    x, y = audit.matched({"a": a, "b": b})
    assert x["seconds"] == (len(audit.interval(a[0]))-1)/30
    assert x["motion"]["a"] == x["motion"]["b"]
    assert y["seconds"] == 0 and y["motion"] == {"a": None, "b": None}


def test_changed_preparation_rejected():
    row = archive()[0]
    row["prefix"]["prep"][1]["issued"][1] += audit.STEP
    with pytest.raises(AssertionError):
        audit.readiness(row, [0.]*5)


def test_changed_second_body_rejected():
    rows = archive()
    rows[1]["local_body"] = rows[0]["local_body"]
    with pytest.raises(AssertionError):
        audit.check(rows, 0)


def test_wrong_camera_update_rejected():
    rows = archive()
    rows[1]["cue"]["estimate"] += .01
    rows[1]["estimate"] = rows[1]["cue"]["estimate"]
    with pytest.raises(AssertionError):
        audit.check(rows, 0)


def test_changed_idle_encoder_rejected():
    rows = archive()
    rows[1]["idle"][2]["encoder"][1] += audit.STEP
    with pytest.raises(AssertionError):
        audit.receipts(rows, False)


def test_reference_readout_and_receipts():
    out = audit.check(archive(), 0)
    assert out["runs"] == [1, 0] and out["active"] == 2
    assert out["hits"] == out["thresholds"][2] == 1
    assert out["reached"] == [1, 0, 0, 0, 0]
    assert out["receipts"] == 1 + 2*(10 + 60 + 75)
    assert json.loads(json.dumps(out, allow_nan=False)) == out
