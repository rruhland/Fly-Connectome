"""CL1952 tests using public synthetic examples only."""
from dataclasses import FrozenInstanceError
from itertools import islice
import json
from math import radians
import subprocess
import sys

import pytest

from scripts.continual import field_receipts as fr
from scripts.continual import field_receipts_score as score

EXAMPLE = score.ROOT / "example"


@pytest.fixture
def data():
    return fr.load(EXAMPLE / "001.json")


def test_reproduce_synthetic_examples():
    for i, raw in enumerate(score.source(), 1):
        built = score.native(raw)
        assert built == fr.load(EXAMPLE / f"{i:03}.json")
        result = score.audit(raw, built)
        assert result["exchanges"] == 75
        assert result["terminal"] == result["eligible"] == result["complete"] == (i != 3)
        assert result["valid_intervals"] == [56, 55, 53][i-1]


def test_isolated_portable_cli():
    raw = subprocess.check_output([sys.executable, "-I", "-S", "-B", fr.__file__,
                                   EXAMPLE / "001.json", EXAMPLE / "003.json"])
    assert [r["eligible"] for r in json.loads(raw)["records"]] == [True, False]
    assert b"exchanges" in raw and b"issued" not in raw and b"home" not in raw


def test_no_release_countdown_or_metadata(data):
    before = fr.parse(data)
    steps = before.steps
    assert steps[0].observation.time == 0
    assert steps[0].observation.q != steps[0].observation.ref
    assert all(s.observation.since_activation is None for s in steps[:19])
    assert steps[19].observation.since_activation == 0
    assert steps[19].observation.ref == steps[0].observation.home
    assert steps[19].observation.q != steps[0].observation.home
    assert steps[-1].observation.active and not steps[-1].request and not steps[-1].receipt
    assert len(steps[-1].observation.frames) == 1
    with pytest.raises(FrozenInstanceError):
        steps[0].observation.time = 3
    data.update(initial_memory={"untouched": True}, optical={"later": True})
    data["summary"].update(end="Timing discontinuity", updates=383, motion={"later": True})
    after = fr.parse(data)
    assert after.steps == steps and not after.eligible
    assert list(after.transitions()) == list(before.transitions())
    data["active"] += .1
    assert tuple(islice(fr.iter_steps(data), 19)) == steps[:19]


def test_corrupt_same_exchange_request_or_receipt_cannot_change_observation(data):
    truth = list(fr.iter_events(data))
    row = data["exchanges"][19]
    i = 19 * 3
    row["ack"] = 0
    events = fr.iter_events(data)
    assert list(islice(events, i + 2)) == truth[:i+2]
    with pytest.raises(fr.InvalidRecord):
        next(events)
    row["request"] = [float("nan")]*5
    events = fr.iter_events(data)
    assert list(islice(events, i + 1)) == truth[:i+1]
    with pytest.raises(fr.InvalidRecord):
        next(events)


def test_missing_future_data_does_not_prefilter(data):
    prefix = list(fr.iter_steps(data))[:30]
    data["summary"]["cycles"] -= 1
    data["exchanges"][-1]["q"] = []
    data["samples"][-1] = {}
    events = fr.iter_steps(data)
    assert list(islice(events, 30)) == prefix
    with pytest.raises(fr.InvalidRecord):
        list(events)


def test_delayed_and_retained(data):
    row = data["exchanges"][38]
    row["request"][1] = .001  # rounds to unchanged target
    step = fr.parse(data).steps[38]
    assert step.request.normalized[1] and not step.receipt.wrote
    assert step.receipt.retained and step.receipt.issued == step.observation.ref
    assert step.observation.time < step.request.sensed <= step.request.chosen
    assert step.request.chosen < step.request.before_write < step.receipt.ack
    assert step.receipt.valid and step.receipt.ack > step.observation.time


@pytest.mark.parametrize("key,value", [
    ("ack", 0), ("wrote", 1), ("wrote", False), ("late", 0),
    ("retained", True), ("chosen", 1e9), ("sensed", 0), ("before_write", 0),
    ("q", [0]*5), ("q", [True]*6), ("q", [5]*6), ("ref", [0]*6),
    ("issued", [0]*6), ("request", [.81]*5), ("request", [0]*5),
    ("output_caps_raw", [100]*5), ("output_caps_raw", [float("inf")]*6),
    ("idle_gap", False), ("idle_gap", True), ("verified_gap", {}),
])
def test_invalid_active_exchange(data, key, value):
    data["exchanges"][19][key] = value
    with pytest.raises(fr.InvalidRecord):
        fr.parse(data)


@pytest.mark.parametrize("key", ["chosen", "request", "wrote", "sensed", "output_caps_raw",
                                 "ack", "late", "ref", "q", "issued", "sampled", "start"])
def test_strict_requires_full_receipts(data, key):
    del data["exchanges"][19][key]
    with pytest.raises(fr.InvalidRecord):
        fr.parse(data)


def test_no_changed_retains_or_gripper(data):
    row = data["exchanges"][19]
    row.update(wrote=False, retained=True)
    with pytest.raises(fr.InvalidRecord, match="Unwritten"):
        fr.parse(data)
    row.update(wrote=True, retained=False)
    row["issued"][5] += .001
    with pytest.raises(fr.InvalidRecord, match="gripper"):
        fr.parse(data)


def test_caps_and_prior_write(data):
    data["exchanges"][38]["output_caps_raw"] = [99]*6
    with pytest.raises(fr.InvalidRecord, match="retained"):
        fr.parse(data)
    row = data["exchanges"][19]
    row.update(wrote=False, retained=True, request=[0]*5, issued=row["ref"])
    with pytest.raises(fr.InvalidRecord, match="retained"):
        fr.parse(data)


def test_hold_and_resume_are_visible_on_next_read(data):
    s = data["exchanges"]
    relay = data["wrist_relay"]
    relay.update(holds=[s[38]["sampled"]], resumed=[s[39]["sampled"]])
    steps = fr.parse(data).steps
    assert steps[38].receipt.hold and not steps[38].observation.hold
    assert steps[39].receipt.resumed and steps[39].observation.hold
    assert steps[40].observation.resumed and not steps[40].observation.hold
    relay["resumed"].clear()
    with pytest.raises(fr.InvalidRecord, match="resume"):
        fr.parse(data)
    relay["holds"] = [s[20]["sampled"]]
    with pytest.raises(fr.InvalidRecord, match="hold"):
        fr.parse(data)


def test_recent_wrist_fallback(data):
    use = [data["active"], data["onset"]["wrist"][18][0]]
    data["wrist_relay"]["uses"] = [use]
    assert fr.parse(data).eligible
    use[1] -= .1
    with pytest.raises(fr.InvalidRecord, match="wrist"):
        fr.parse(data)


def test_calibrated_limits_and_travel(data):
    data["limits"][0] = [-1, 1]
    obs = fr.parse(data).steps[0].observation
    assert obs.limits[0] == pytest.approx((obs.home[0]-radians(8), obs.home[0]+radians(8)))
    assert obs.limits[1] == tuple(data["limits"][1])
    data["home"][0] += .03
    with pytest.raises(fr.InvalidRecord, match="held reference"):
        fr.parse(data)


def test_malformed_terminal_read(data):
    last = data["terminal_feedback"]
    last["request"] = [0]*5
    with pytest.raises(fr.InvalidRecord, match="terminal"):
        fr.parse(data)
    del last["request"]
    last["ref"][0] += .01
    with pytest.raises(fr.InvalidRecord, match="reference"):
        fr.parse(data)


def test_unpaired_final_frames_never_go_to_earlier_observation(data):
    paired = fr.parse(data)
    del data["terminal_feedback"]
    parsed = fr.parse(data)
    assert parsed.steps == paired.steps[:-1]
    assert parsed.unpaired == 1 and not parsed.eligible
    assert len(list(parsed.transitions())) == len(list(paired.transitions())) - 1
    data["samples"][-1]["sampled"] -= .04
    with pytest.raises(fr.InvalidRecord):
        fr.parse(data)


def test_late_final_or_interior(data):
    del data["terminal_feedback"]
    last = data["exchanges"][-1]
    last.update(ack=last["sampled"] + .1)
    with pytest.raises(fr.InvalidRecord, match="Late"):
        fr.parse(data)
    last["late"] = True
    result = fr.parse(data)
    assert not result.eligible and not result.steps[-1].receipt.valid
    data["exchanges"][20]["late"] = True
    with pytest.raises(fr.InvalidRecord, match="late"):
        fr.parse(data)


def test_idle_interval(data):
    first = data["exchanges"][0]
    for name in ("start", "sampled", "sensed", "chosen", "before_write", "ack"):
        first[name] -= .03
    with pytest.raises(fr.InvalidRecord, match="Discontinuous"):
        fr.parse(data)
    data["exchanges"][1]["idle_gap"] = True
    assert fr.parse(data).eligible
    first["wrote"] = True
    with pytest.raises(fr.InvalidRecord):
        fr.parse(data)


def test_verified_restart_does_not_bridge_missing_interval(data):
    del data["terminal_feedback"]
    data["samples"][-1]["sampled"] += .055
    prev, row = data["exchanges"][-2:]
    t = prev["sampled"]
    for name in ("start", "sampled", "sensed", "chosen", "before_write", "ack"):
        row[name] += .055
    row["verified_gap"] = dict(joint=fr.JOINTS[1], outcome="verified_outlier", checks=3,
                               ref=row["ref"], output_caps_raw=row["output_caps_raw"],
                               start=t+.025, sampled=t+.064, deadline=t+.074)
    a = fr.parse(data)
    assert not a.steps[-1].observation.valid and not a.eligible
    assert "verified gap" in a.reasons
    assert len(list(a.transitions())) == 54
    row["request"][0] = .001
    with pytest.raises(fr.InvalidRecord, match="restart"):
        fr.parse(data)


def test_substitution_stops_at_first_untrusted_endpoint(data):
    data["substitutions"] = [dict(sampled=data["exchanges"][24]["sampled"],
                                  axes=[2], estimates=[-.4])]
    a = fr.parse(data)
    assert not a.eligible and not a.steps[24].observation.valid
    assert len(list(a.transitions())) == 4


def test_active_must_be_supported(data):
    del data["terminal_feedback"]
    data["exchanges"] = data["exchanges"][:2]
    data["summary"].update(cycles=2, captures=0)
    data.update(samples=[], marks=[], table_processing=[])
    data["onset"]["wrist"] = []
    parsed = fr.parse(data)
    assert not parsed.eligible and "missing activation receipt" in parsed.reasons
    data["active"] = None
    data["summary"].update(detected_release=False)
    assert "inactive" in fr.parse(data).reasons


def test_unknown_and_incomplete_captures(data):
    data["summary"].update(captures=0)
    with pytest.raises(fr.InvalidRecord, match="Incomplete"):
        fr.parse(data)
    data["summary"].update(captures=len(data["samples"]), role="frozen")
    with pytest.raises(fr.InvalidRecord):
        fr.parse(data)


@pytest.mark.parametrize("field,index,n,value", [
    ("marks", 0, 1, [0, 0, -1]), ("marks", 0, 0, [float("nan"), 0]),
    ("marks", 1, 2, [500, 140, 6]), ("marks", 4, 2, [120, 140, 6]),
    ("table_processing", 0, 1, 1e9), ("table_processing", 0, 2, False),
    ("samples", 0, "point", [1, 2, 3]), ("samples", 0, "stamp", 1e9),
    ("samples", 0, "sampled", 0),
])
def test_misaligned_or_invalid_cameras(data, field, index, n, value):
    data[field][index][n] = value
    with pytest.raises(fr.InvalidRecord):
        fr.parse(data)


def test_repeated_wrist_must_not_change(data):
    clocks = data["onset"]["wrist"]
    assert clocks[3] == clocks[4]
    clocks[4][1] -= .0001
    with pytest.raises(fr.InvalidRecord, match="repeated"):
        fr.parse(data)
    clocks[4] = None
    with pytest.raises(fr.InvalidRecord, match="clock"):
        fr.parse(data)


def test_partial_is_explicit_and_never_grants_updates(data):
    raw = score.source()[0]
    with pytest.raises(fr.InvalidRecord):
        fr.parse(raw)
    for record in (raw, data, *(fr.load(p) for p in score.EARLIER.glob("*.json"))):
        partial = fr.parse(record, partial=True)
        assert not partial.eligible and not partial.complete and partial.partial
        assert not list(partial.transitions())
        assert all(not s.observation.valid for s in partial.steps)
    assert fr.summary(fr.parse(raw, partial=True))["written"] is None


def test_invalid_source_is_redacted(tmp_path):
    p = tmp_path / "secret-name.json"
    for bad in ['{"name":3,"name":4}', '{"name":NaN}', '{[bad json']:
        p.write_text(bad)
        with pytest.raises(fr.InvalidRecord) as e:
            fr.load(p)
        assert "name" not in str(e.value)
    link = tmp_path / "link.json"
    link.symlink_to(p)
    with pytest.raises(fr.InvalidRecord, match="local"):
        fr.load(link)


def test_exchange_begin_and_joint_order(data):
    a = fr.parse(data)
    assert a.steps[0].observation.start == pytest.approx(-.011)
    assert a.steps[-1].observation.start is None
    data["drive"] = {"joints":list(reversed(fr.JOINTS))}
    with pytest.raises(fr.InvalidRecord, match="order"):
        fr.parse(data)
