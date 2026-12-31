"""CL2068. Public triggering, retention and independently responsive controls."""
import json
import sys

import numpy as np
import pytest

from scripts.continual import rival_rise68 as motor, rival_rise68_score as score

F = np.array([.22, 1.31, .63, .04, -2.33, .1])
P = np.array([.18, -.86, .93, .04, -2.5, 2.5])


def test_wait_is_directional_and_timed(monkeypatch):
    low = F.copy()
    low[1] -= .080
    high = F.copy()
    high[1] += .040
    monkeypatch.setattr(motor, "renewed", lambda track: (6, low) if len(track) == 7 else None)
    monkeypatch.setattr(motor, "second", lambda k, x: high if x is not None else None)
    x = motor.Reading(F)
    for _ in range(10):
        assert x.read(P) is None
    t, got = x.read(P)
    assert t == 10
    np.testing.assert_array_equal(got, high)
    assert x.read(None) is None
    early = motor.Reading(F, "stock")
    assert [k for k in range(30) if early.read(P) is not None] == [6]
    missed = motor.Reading(F)
    assert all(missed.read(None if k == 10 else P) is None for k in range(20))


def test_calibration_requires_evidence_and_respects_sign():
    model = motor.Height()
    low = F.copy()
    low[1] -= .08
    x = motor.features(F, low, P, P)
    assert model.predict(x) == 0.
    assert motor.features(F, low, P, None) is None
    model.observe(None, .94)
    model.observe(x, np.nan)
    assert not model.n
    model.observe(x, .05)
    assert model.n == 1
    assert motor.defer(F, low, "warm", model.predict(x))
    assert not motor.defer(F, low, "reverse", model.predict(x))
    assert not motor.defer(low, F, "confirm")
    with pytest.raises(ValueError):
        motor.Reading(F, "warm")


def test_late_read_missing_or_nonincoming():
    for x in (None, P[:5], [*P[:5], np.inf], [0., -1.4, 1., 0., -2., 3.],
              [0., -1., 1., 0., 1., 2.]):
        assert motor.second(23, x) is None
    y = motor.camera.flight(P, True)[0]
    y[2] += 23/60.
    np.testing.assert_array_equal(motor.second(23, P), y)


def test_public_readout_has_no_simulation_setup():
    import subprocess
    subprocess.run([sys.executable, "-c", "import sys; from scripts.continual import "
                    "rival_rise68, rival_rise68_score; assert 'mujoco' not in sys.modules"], check=True)


def test_lock_and_panel_displacement():
    from scripts.continual import rival_rise68_transfer as lock
    assert lock.LOCK in lock.verify()
    dev = {k: score.report(v) for k, v in score.read("trials.json.gz")["panels"].items()}
    assert score.gate(dev) == dict(net=5, stable=9, passed=True)
    extra = score.report(score.read("transfer.json.gz")["panels"]["stride"])
    assert extra["grades"]["confirm"]["lost"] == [[6, 2, 3]]
    assert score.gate({"stride": extra}, (1, 0)) == dict(net=1, stable=-1, passed=False)


def test_reactive_replay_and_disputed_outcomes():
    from scripts.continual import rival_rise68_report as report
    summary = json.loads((score.ROOT/"summary.json").read_bytes())
    for path in ("trials", "transfer"):
        for panel, rows in score.read(path+".json.gz")["panels"].items():
            replay = score.read(f"live-{panel}.json.gz")
            measured = report.compare(replay, rows)
            assert measured == summary["live"][panel]
            assert measured["different_nominal"] == []
    disputed = summary["stress"]
    assert len(disputed) == 3
    assert {tuple(r["index"]) for r in disputed} == {(6, 2, 3), (20, 0, 2), (22, 0, 4)}
    for r in disputed:
        a, b = (r["results"][k] for k in ("stock", "confirm"))
        assert a["same"]["win"] != b["same"]["win"]
