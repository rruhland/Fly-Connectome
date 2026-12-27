"""Reference boundary checks, conditional learning and independent CL1854 audit."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import body_practice as motor
from scripts.continual import body_practice_followup as followup
from scripts.continual import body_practice_check as check
from scripts.continual import body_practice_score as score
from scripts.continual import body_practice_speed as speed
from scripts.continual import body_practice_stop as stop
from scripts.continual import body_practice_trials as trials


def synthetic():
    impulses = np.zeros((3, 3, 8))
    impulses[:, :, 0] = np.array([.75, 1., 1.25])[:, None]
    return impulses, impulses[1], (np.zeros((8, 3)), np.zeros((8, 3)))


def test_moments_and_bad_packets():
    library, goal, prep = synthetic()
    gain, delay = motor.moments(np.roll(goal, 2, axis=1))
    np.testing.assert_array_equal(gain, np.ones(3))
    np.testing.assert_array_equal(delay, np.full(3, 2))
    with pytest.raises(ValueError):
        motor.moments(goal*0)
    actor = motor.Controller(library, goal)
    actor.reset(prep)
    for q, request in [([0, 1, np.nan], [0, 0, 0]), ([0, 1, 2], [1, 2, np.inf])]:
        with pytest.raises(ValueError):
            actor.act(q, request)


def test_endpoint_requires_eight_actual_quiet_writes():
    library, goal, prep = synthetic()
    for count in (7, 8):
        for role in ("full", "no_endpoint", "reset"):
            actor = motor.Controller(library, goal, role)
            actor.reset(prep)
            actor.act(np.zeros(3), [2., 0., -2.])
            for _ in range(count):
                actor.act([2., 0., -2.], np.zeros(3))
            actor.end([2., 0., -2.])
            actor.reset(prep)
            if count == 8 and role == "full":
                np.testing.assert_allclose(actor.weight, [.7])
                np.testing.assert_allclose(actor.xx, .7*np.array([4., 0., 4.]))
            else:
                np.testing.assert_array_equal(actor.xx, np.zeros(3))


def test_frozen_keeps_preparation_during_active_updates():
    library, goal, prep = synthetic()
    learner, frozen = (motor.Controller(library, goal, role) for role in ("full", "frozen"))
    for a in learner, frozen:
        a.reset(prep)
        a.act(np.zeros(3), np.full(3, 4.))
        a.act(np.full(3, 7.), np.full(3, 4.))
    np.testing.assert_allclose(frozen.impulse, frozen.opening)
    assert np.all(learner.impulse.sum(1) > frozen.impulse.sum(1))
    np.testing.assert_allclose(frozen.model.p, learner.model.p)


def test_braking_and_budget_at_every_prefix():
    library, goal, prep = synthetic()
    a = speed.Limited(library, goal)
    a.reset(prep)
    rng = np.random.default_rng(42)
    previous = np.zeros(3)
    balance = 0.
    for _ in range(500):
        request = rng.integers(-8, 9, 3)
        request[rng.random(3) < .3] = 0
        q = rng.integers(-34, 35, 3)
        step = a.act(q, request)
        assert abs(a.position).max() <= 34 and abs(step).max() <= 8
        assert abs(step-previous).max() <= 4
        stop_axis = request == 0
        minimum = np.sign(previous) * np.maximum(0, abs(previous)-4)
        np.testing.assert_array_equal(step[stop_axis], minimum[stop_axis])
        assert speed.charge(step) <= balance + speed.charge(a.raw_rate)
        balance += np.sum(a.raw_rate**2-step**2)
        assert balance == a.balance
        np.testing.assert_array_equal(a.model.x[:, 0], step)
        np.testing.assert_allclose(a.model.pred, np.einsum("jab,jb->ja", a.model.models, a.model.x))
        previous = step
    with pytest.raises(ValueError):
        speed.project(np.ones(3), np.ones(3), 0.)


def test_rapid_clock_and_settle_at_endpoint():
    rates = np.zeros((2, 16, 1, 3))
    rates[0, [0, 1, 4], 0, 0] = [4., -4., 4.]
    rates[1, [0, 1, 5], 0, 0] = [4., -4., 4.]
    turns, rapid = score.reversals(rates)
    np.testing.assert_array_equal(turns[:, 0, 0], [2, 2])
    np.testing.assert_array_equal(rapid[:, 0, 0], [1, 0])
    pos = np.zeros((1, 32, 1, 3))
    pos[:, 17, 0, 0] = .51
    pos[:, 18, 0, 0] = .5
    stats = score.signal(pos, np.zeros((1, 31, 1, 3)))
    assert stats["settle"].item() == pytest.approx(2000/30)
    assert stats["overshoot"].item() == .51
    assert stats["travel"].item() == 1.02


def test_source_pins():
    trials.verify()
    for source in (followup.SOURCES, check.SOURCES):
        for k, v in json.loads(source.read_text()).items():
            assert sha256(Path(k).read_bytes()).hexdigest() == v


@pytest.mark.parametrize("basename,summary", [
    ("results.json.gz", "summary.json"), ("speed.json.gz", "speed_summary.json"),
    ("brake.json.gz", "brake_summary.json")])
def test_receipts_schedules_and_stop_times(basename, summary):
    path = trials.ROOT / basename
    d = trials.read(path)
    s = json.loads((trials.ROOT/summary).read_text())
    timing = "brake_stops.json" if basename == "brake.json.gz" else "stops.json"
    times = json.loads((trials.ROOT/timing).read_text())
    assert d["roles"] == s["roles"]
    assert s["source"] == trials.digest(path)
    pins = {"results.json.gz": trials.SOURCES, "speed.json.gz": followup.SOURCES,
            "brake.json.gz": check.SOURCES}[basename]
    assert d["sources"] == trials.digest(pins)
    for label, rows in d["panels"].items():
        assert len(rows) == (144 if label == "reused" else 192)
        stats = s["stats"][label]["all"]
        u, q, actual, target = (np.array([r[k] for r in rows])
                                 for k in ("u", "q", "actual", "target"))
        np.testing.assert_array_equal(q, np.floor(actual+.5))
        assert abs(u).max() <= 8 and abs(u.cumsum(1)).max() <= 34
        assert abs(np.diff(u, axis=1, prepend=0.)).max() <= 4
        assert not u[:, 17:, 2:].any()
        error = abs(q[:, 1:] - target[:, :, None]).mean((1, 3))
        np.testing.assert_allclose(error.mean(0), stats["full"])
        np.testing.assert_array_equal((error <= 2.).sum(0), stats["success"])
        for i, ms in enumerate(times["milliseconds"]):
            k = 16 + ms*30//1000
            expected = abs(actual[:, k] - target[:, -1, None]).mean((0, 2))
            np.testing.assert_allclose(expected, times["panels"][label]["position"][i])
        if label == "fresh":
            for rates in u:
                followup.verify(rates)
        if label == "brake":
            np.testing.assert_array_equal(u[:, :16, -1], u[:, :16, 2])
            np.testing.assert_array_equal(actual[:, :17, -1], actual[:, :17, 2])
            expected = np.sign(u[:, 15, 2])*np.maximum(0., abs(u[:, 15, 2])-4.)
            np.testing.assert_array_equal(expected, u[:, 16, -1])
            cost = (u*u).sum(-1).cumsum(1) + (np.maximum(0., abs(u)-4.)**2).sum(-1)
            assert (cost[:, :, 2:] <= cost[:, :, :1]).all()
        if label == "reused":
            old = trials.read(trials.ARCHIVE)["rows"]
            for i, r in enumerate(old):
                np.testing.assert_array_equal(u[i, :, :2], np.asarray(r["u"])[:, :2])
                np.testing.assert_array_equal(q[i, :, :2], np.asarray(r["q"])[:, :2])
        for h in range(24):
            group = [r for r in rows if r["h"] == h]
            assert len({r["key"] for r in group if r["key"] != "other"}) == len(group)//2
            for j, r in enumerate(group):
                assert r["j"] == j and len(r["prior"]) == j
                if j == 0:
                    np.testing.assert_array_equal(np.asarray(r["u"])[:, 2],
                                                  np.asarray(r["u"])[:, d["roles"].index("reset")])


def test_independent_tracking_and_omission_comparisons():
    """Recalculate the final panel's paired claims directly from trajectories."""
    d = trials.read(trials.ROOT/"brake.json.gz")
    rows = d["panels"]["brake"]
    roles = d["roles"]
    stats = json.loads((trials.ROOT/"brake_summary.json").read_text())["stats"]["brake"]
    full = roles.index("full")
    error = np.stack([abs(np.asarray(r["q"])[1:] - np.asarray(r["target"])[:, None]).mean((0, 2))
                      for r in rows])
    groups = np.array([r["h"] for r in rows])
    for name, mask in {
        "second": [r["j"] == 1 for r in rows],
        "switch": [r["j"] == r["schedule"].find("B") for r in rows],
        "back": [r["j"] == r["schedule"].find("BA") + 1 for r in rows],
        "repeat": [r["j"] > 0 and r["schedule"][r["j"]-1:r["j"]+1] in ("AA", "BB")
                   for r in rows],
        "all": [True]*len(rows),
    }.items():
        selected = error[mask]
        np.testing.assert_allclose(selected.mean(0), stats[name]["full"])
        good = selected <= 2.
        np.testing.assert_array_equal((good & ~good[:, full, None]).sum(0), stats[name]["lost"])
        np.testing.assert_array_equal((~good & good[:, full, None]).sum(0), stats[name]["saved"])
        leave_out = np.stack([selected[groups[mask] != h].mean(0) for h in range(24)])
        minimum = np.min(leave_out - leave_out[:, full, None], axis=0)
        np.testing.assert_allclose(minimum, stats[name]["full_paired"]["omit"], atol=1.e-12)
