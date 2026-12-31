"""Causal timing, actuator constraints and scalar cross-checks for simulated public drives."""
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import clock_power132 as adapter
from scripts.continual import clock_power132_panel as panel, clock_power132_score as score
from scripts.continual import clock_power132_verify as check


def saved(name, index=0):
    return json.load(gzip.open(panel.path(name, index)))["trials"]


def selected(trial, role="carry"):
    return trial["paths"][trial["roles"][role]["index"]]


@pytest.mark.parametrize("j", (0, 4))
def test_earlier_trajectory_is_identical(j):
    p, camera, cfg = panel.room("legacy", 0)
    old = json.load(gzip.open(panel.earlier.ROOT/"proxy-0.json.gz"))["groups"]["ready"][j]
    actor = adapter.active.Actor(panel.earlier.settings(), adapter.active.Curve(**old["before"]))
    result = adapter.play(p[j], camera(j), j, actor, profile=(8, 4), idle_gap=True, **cfg[j])
    for k in ("record", "dense_hash", "end", "power", "held", "motion", "until", "markers"):
        assert result[k] == old[k]
    assert result["eligible"] == adapter.reader.parse(old["record"]).eligible
    if j == 4:
        assert not result["eligible"]


def test_first_activation_on_own_camera_history():
    rows = saved("ordinary")
    for trial in rows:
        assert all(lesson["cue"] == trial["roles"]["carry"]["cue"] for lesson in trial["roles"].values())
    assert selected(rows[0]) == selected(rows[0], "reset")
    assert any(selected(r) != selected(r, "reset") for r in rows[1:])


def test_no_update_across_fault():
    rows = saved("ordinary")
    broken = [r for r in rows if selected(r)["end"] == "Timing discontinuity"]
    assert broken
    for trial in broken:
        row = selected(trial)
        assert row["cut"] <= row["power"] and not row["eligible"]
        assert trial["roles"]["carry"]["before"] == trial["roles"]["carry"]["after"]


def test_delay_after_first_active_decision():
    a = selected(saved("ordinary")[0])
    b = selected(saved("delayed")[0])
    assert a["start"] == b["start"]
    first = [next(r for r in row["record"]["exchanges"] if r["wrote"]) for row in (a, b)]
    assert all(first[0][k] == first[1][k] for k in ("sampled", "ref", "issued", "q"))
    assert first[1]["ack"]-first[0]["ack"] == pytest.approx(.009)


def test_range_check_before_external_input():
    for kw in ({"profile": (17, 8)}, {"extra_write": -.0001}, {"extra_write": np.nan},
               {"schedule": "not-a-clock"}, {"extra_write": .01}):
        with pytest.raises(ValueError):
            adapter.play(None, None, 0, None, **kw)


def test_no_past_gap_without_unchanged_idle():
    obs = SimpleNamespace(time=.057, ref=(0.,)*5, valid=True, hold=False, resumed=False)
    actor = SimpleNamespace(when=0., home=obs.ref, active=False, pre_write=None)
    previous = dict(wrote=True, issued=[0.]*6, ref=[0.]*6, request=[0.]*5)
    with pytest.raises(ValueError):
        adapter.request(actor, obs, True, False, previous)
    previous["wrote"] = False
    actor.active = True
    with pytest.raises(ValueError):
        adapter.request(actor, obs, True, False, previous)


def test_distinct_hold_windows():
    row = selected(saved("ordinary")[0])
    assert row["hold"]["counts"] == row["held"]
    assert row["hold"]["face_mm"] > row["hold"]["end_mm"]
    assert row["hold"]["face_mm"] > row["later"]["face_mm"] > 0
    assert row["hold"]["rise_mm"] > 0


def test_counterfactual_tilt_preserves_other_parameters():
    positive = panel.room("higher", 3)[0]
    negative = panel.room("tilt", 3)[0]
    keep = np.ones(192, dtype=bool)
    keep[[108, 121, 122, 123]] = False
    np.testing.assert_array_equal(positive[:, keep], negative[:, keep])
    np.testing.assert_array_equal(positive[:, 108], -negative[:, 108])
    np.testing.assert_allclose(np.linalg.norm(negative[:, 121:124], axis=1), 1., atol=1.e-12)


def test_independent_scalar_public_decision():
    groups, counts, _ = check.read("ordinary", 0, set())
    assert counts["paths"] >= 8
    assert counts["reads"] > 0
    effect = score.relative(groups["carry"], groups["reset"])
    assert effect["early"] == 0
    assert effect["pair"]["net"] == effect["pair"]["gained"]-effect["pair"]["lost"]


def test_shoulder_two_count_threshold():
    assert check.rapid([[0, 0, 0], [2, 1, 4], [0, -3, 3]]) == [1, 0, 0]
    assert check.rapid([[0, 0, 0], [-2, 3, 4], [2, -3, 1]]) == [1, 1, 1]
    assert check.rapid([]) == [0, 0, 0]


def test_unexpected_motor_rejected():
    with pytest.raises(ValueError):
        check.controller((8, 8))


def test_empty_group():
    assert score.quality([])["count"] == [0]*6
    assert score.quality([])["median"] is None


def test_no_pruning_and_impact_threshold():
    groups, _, _ = check.read("ordinary", 0, set())
    report = score.summary(groups["carry"])
    assert report["all"]["n"] == 8
    assert report["low"]["total"] >= report["all"]["total"] >= report["high"]["total"]
    assert report["cut"]["total"] <= report["all"]["total"]
    assert report["active"] >= report["valid"]
    assert len(report["sequence"]) == 8


def test_wait_scorable_without_backward_hold():
    row = selected(saved("change", 9)[5])
    assert not row["active"] and row["start"] is None
    assert row["scores"] == [0, 0, 0]
    assert row["hold"]["face_mm"] == 0


def test_interrupt_every_receipt():
    from scripts.continual.clock_power132_risk import HEADER, receipts, report
    p, _, cfg = panel.room("ordinary", 0)
    trial = selected(saved("ordinary")[0])
    seq = receipts(p[0], cfg[0], trial)
    assert seq.shape == (sum(bool(x["wrote"] or x.get("retained"))
                            for x in trial["record"]["exchanges"]), len(HEADER))
    assert all(np.diff(seq[:, 0]) > 0)
    assert np.all(seq[:, 4] >= seq[:, 6]) and np.all(seq[:, 5] >= seq[:, 7])
    assert seq[-1, 0] == trial["record"]["exchanges"][-1]["ack"]
    stats = report([seq])
    assert stats["worst"]["first"][-1] >= stats["last"]["first"][-1]
    assert not len(receipts(None, {}, selected(saved("change", 9)[5])))
