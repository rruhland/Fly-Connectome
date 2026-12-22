from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.bouncing.servo_score import (Archive, MS, Segment, broken, fit, native, segments,
                                         summary)
from scripts.continual.bounce_servo import Response, Write


def write():
    return Write("wrist_flex", 1000, 1100, 300, 20, 200)


def test_response_features_follow_a_write():
    w = write()
    assert w.profile(.05, .07) == 0
    assert w.profile(.17, .07) == pytest.approx(10.)
    assert w.profile(.33, .07) == pytest.approx(55.5)
    assert w.profile(.8, .07) == 100
    assert broken(w).profile(.8, .07) == -100
    with pytest.raises(ValueError):
        w.profile(-1., 0.)
    with pytest.raises(ValueError):
        Write("wrist_flex", np.nan, 100, 20, 10, 20)
    p = dict(positive_delay_ms=70, acceleration_ticks_s2_per_raw=100, speed_scale=1,
             positive_endpoint_offset_ticks=0, cap200_positive_speed_ceiling_deg_s=None)
    assert native(w, .33, {w.joint: {"parameters": p}}) == w.profile(.33, .07)


def test_feedback_is_the_only_learning_event():
    w, model = write(), Response()
    before = model.predict(w, .2)
    assert model.n == 0
    model.learn(w, .2, 3.)
    assert 3 < model.predict(w, .2) < before
    with pytest.raises(ValueError):
        model.learn(w, .2, float("inf"))
    assert model.n == 1


def row(t, kind, reg=None, value=None):
    w = write()
    req = dict(register=reg, raw=True)
    if kind == "motion":
        req = dict(goals={w.joint: w.target}, speeds={w.joint: w.speed},
                   accelerations={w.joint: w.acceleration})
    return dict(start_ns=t*MS, end_ns=(t+1)*MS, event=kind,
                request=req, result={w.joint: value})


def test_write_boundaries_and_observation_cutoff():
    rows = [row(0, "read", "Torque_Limit", 200),
            row(10, "read", "Present_Position", 1000), row(20, "motion"),
            row(52, "read", "Present_Position", 1000),
            row(54, "read", "Present_Position", 1001),
            row(121, "read", "Present_Position", 1004),
            row(129, "write", "Goal_Position"),
            row(132, "motion"), row(221, "read", "Present_Position", 1099),
            row(300, "motion")]
    counts = Counter()
    s, = segments(rows, counts)
    assert counts["no_recent_position"] == 2
    assert list(s.cases()) == [(33, write(), .0335, 1), (100, write(), .1005, 4)]
    warm, wrong, sizes = fit([s, Segment(121*MS, {})], 121*MS)
    assert warm.n == wrong.n == 1 and sizes == {33: 1}
    with pytest.raises(ValueError):
        summary([{"a": 0}, {"b": 1}])


def test_replay_checks_before_use(tmp_path):
    name = "a.json"
    (tmp_path / name).write_bytes(b"{}")
    files = {name: dict(sha256=sha256(b"{}").hexdigest())}
    (tmp_path / "manifest.json").write_text(json.dumps(dict(files=files)))
    archive = Archive(tmp_path)
    assert archive.read(name) == {}
    (tmp_path / name).write_bytes(b"[]")
    with pytest.raises(ValueError):
        archive.checked(name)
