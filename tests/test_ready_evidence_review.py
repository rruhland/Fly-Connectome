import json
from pathlib import Path

import pytest

from scripts.continual.ready_evidence_review import ready, travel


def record():
    return json.loads(Path("artifacts/cl1300_ready_feedback/example/drop-0.json").read_bytes())


def test_unknown_positions_are_not_rejections():
    data = record()
    assert ready(data)["state"] == "no recorded point flags"
    assert ready(dict(data, active=None)) == {"state": "inactive"}
    with pytest.raises(ValueError):
        ready(dict(data, summary={"demo": True}))


def test_explicit_rejection_keeps_visible_ball_and_body_response():
    data = record()
    for sample in data["samples"]:
        sample["point"] = [0., 0., 0.] if sample["sampled"] != data["active"] else None
    result = ready(data)
    assert result["state"] == "visible ball without reconstructed position"
    assert result["first_ms"] == 0 and result["motion"]["intervals"] == 3
    assert result["held_scale"] and result["gap_r"] is not None
    assert result["later_supported"] > 0


def test_invalid_frames_and_unknown_scale():
    data = record()
    for frame, marks in zip(data["samples"], data["marks"], strict=True):
        if frame["sampled"] < data["active"]:
            marks[1] = None
    assert ready(data)["held_scale"] is False
    data["samples"][1]["stamp"] = data["samples"][0]["stamp"]
    with pytest.raises(ValueError):
        ready(data)


def test_followthrough_stops_at_gap():
    tape = [(t, [0., q, 0.], [0.]*3) for t, q in ((0, 0), (32, 1), (66, 1.4), (130, 5))]
    motion = travel(tape, 1)
    assert motion["intervals"] == 1 and motion["peak_abs_deg"] == [0., .4, 0.]
    assert motion["changed_targets"] == 0
    assert travel(tape, 3)["peak_abs_deg"] is None
