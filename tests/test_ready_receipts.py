"""Read-only Ready v3 comparisons. Fixtures use existing development logs."""
import gzip
import json

import pytest

from scripts.continual import ready_receipts as reader
from scripts.continual import ready_receipts_score as score


@pytest.fixture
def data():
    path = score.SOURCE/"cl1420/vision/local/part-0.json.gz"
    return score.convert(json.loads(gzip.decompress(path.read_bytes()))[0])


def test_support():
    state = reader.Support()
    assert state.read(0., []) == "unknown point"
    assert state.read(.01, [(0., True)]) is None
    assert state.read(.07, []) == "stale point"
    assert state.read(.11, [(.08, True), (.10, False)]) == "missing point"
    with pytest.raises(ValueError, match="order"):
        state.read(.12, [(.10, True)])


def test_terminal_is_not_a_receipt(data):
    replay = reader.Session()
    old = reader.Session()
    first, _ = old.replay(data)
    later, _ = replay.replay(score.with_terminal(data))
    assert later["terminal_frames"] == 1
    assert later["comparisons"] == first["comparisons"]
    assert replay.profile.save() == old.profile.save()


def test_missing_limits(data):
    del data["limits"]
    summary, audit = reader.Session().replay(data)
    assert summary["envelope"] is False
    assert not summary["comparisons"] and not audit


def test_boundaries():
    a = reader.COUNT
    data = dict(home=[0.]*5, limits=[[-.4, .4], [-.4, 2.5*a], [-.5*a, .4], [-a, a], [-1., 1.]])
    limits = reader.envelope(data)
    assert reader.bounded([0.]*5, [3, -2, -2], limits) == [2, 0, -1]
    assert reader.bounded([0., 1.4*a, 0., 0., 0.], [4, -1, 2], limits) == [1, 0, 1]
    with pytest.raises(ValueError, match="outside envelope"):
        reader.bounded([0., 3*a, 0., 0., 0.], [0,0,0], limits)


def test_interruption_memory(data):
    session = reader.Session()
    state = session.profile.save()
    data["summary"]["end"] = "Timing discontinuity"
    row, _ = session.replay(data)
    assert row["lesson"] == "interrupted" and session.profile.save() == state
    assert row["comparisons"]


def test_gap_and_hold(data):
    at = data["active"]
    log = [row for row in data["exchanges"] if row["sampled"] >= at]
    data["wrist_relay"] = dict(holds=[log[1]["sampled"]])
    log[4]["verified_gap"] = {}
    result, audit = reader.Session().replay(data)
    assert result["fault"] == "verified gap" and result["lesson"] == "interrupted"
    assert result["reason"] == "recorded hold"
    assert all(v["i"] < 1 for v in result["comparisons"])
    assert all(v["i"] < 4 for v in audit)


def test_partial_fields(data):
    for sample in data["samples"]:
        sample.pop("point")
    result, _ = reader.Session().replay(data)
    assert not result["comparisons"] and result["reason"] == "unknown point"


def test_wrist_uses_both_clocks(data):
    i = next(i for i, marks in enumerate(data["marks"]) if marks[2])
    s, m = data["samples"][i], data["marks"][i]
    when = s["sampled"]
    blade = data["survey"]["blade"]
    assert not reader.frame(s, m, [when-.069, when], blade)[-1]
    assert reader.frame(s, m, [when-.067, when], blade)[-1]
    data["onset"]["wrist"][i] = [when-.005, when+.001]
    with pytest.raises(ValueError, match="Wrist mark"):
        reader.Session().replay(data)


@pytest.mark.parametrize("cause", ["orphan", "late", "bad terminal", "reference", "between"])
def test_corrupt_inputs(data, cause):
    session = reader.Session()
    prior = session.profile.save()
    data = score.with_terminal(data)
    if cause == "late":
        s = data["samples"][0]
        data["table_processing"] = [[s["stamp"], s["sampled"]+.001, True]]
    elif cause == "reference":
        data["exchanges"][-1]["ref"][1] += reader.COUNT
    elif cause == "bad terminal":
        data["terminal_feedback"]["ref"][1] += reader.COUNT
    elif cause == "between":
        data["samples"][0]["sampled"] += .001
    else:
        data.pop("terminal_feedback")
        result, _ = session.replay(data)
        assert result["fault"] == "unassociated final capture" and prior == session.profile.save()
        return
    with pytest.raises(ValueError):
        session.replay(data)
    assert prior == session.profile.save()


def test_explicit_clocks_and_no_side_effects(data):
    for row in data["exchanges"]:
        t = row["sampled"]
        row.update(start=t-.010, before_write=t+.001, ack=t+.008, late=False)
    data["table_processing"] = [[s["stamp"], s["sampled"], True] for s in data["samples"]]
    previous = json.dumps(data)
    reader.Session().replay(data)
    assert previous == json.dumps(data)
    data["exchanges"][0]["ack"] = data["exchanges"][0]["sampled"]-.003
    with pytest.raises(ValueError, match="clock"):
        reader.Session().replay(data)


def test_bad_point_and_changed_grip_are_rejected(data):
    data["samples"][0]["point"] = []
    with pytest.raises(ValueError, match="point"):
        reader.Session().replay(data)
    data["samples"][0]["point"] = None
    for row in data["exchanges"]:
        for key in ("q", "ref", "issued"):
            row[key] = [*row[key], 0.]
    data["exchanges"][0]["issued"][5] = .01
    with pytest.raises(ValueError, match="Gripper"):
        reader.Session().replay(data)
