"""Causality, matched brackets, response timing and the portable monitoring reader."""
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.continual import movement_horizon as motor
from scripts.continual import movement_horizon_audit as audit
from scripts.continual import movement_horizon_challenge as challenge
from scripts.continual import movement_horizon_monitor as desk
from scripts.continual import movement_horizon_reader as reader
from scripts.continual import movement_horizon_trials as trial

ROOT = trial.ROOT


def test_monitor_is_a_held_convolution_and_excludes_current_interval():
    rng = np.random.default_rng(8)
    kernel = rng.normal(size=(3, 8))
    taps = rng.integers(-8, 9, (3, 8)).astype(float)
    brake = motor.minimum(taps[:, 0])
    future = np.array([np.convolve(np.r_[x[::-1], b], h)[8:16]
                       for x, b, h in zip(taps, brake, kernel, strict=True)])
    np.testing.assert_allclose(motor.pending(kernel, taps), future.sum(1))
    np.testing.assert_allclose(motor.monitor(kernel[None], taps, brake)[0], abs(future).sum(1))
    with pytest.raises(ValueError):
        motor.monitor(kernel[None], taps, [0., np.nan, 0.])


def test_trim_respects_braking_direction_and_zero_requests():
    kernel = np.zeros((3, 8))
    kernel[:, 2] = 1.
    taps = np.zeros_like(kernel)
    taps[:, 0] = [-8., 6., 4.]
    raw = np.zeros_like(taps)
    correction = motor.trim(kernel, taps, raw, np.array([-4., 2., 0.]), np.array([1, 1, 0]))
    np.testing.assert_array_equal(correction, [-4., 4., 0.])
    taps[0, 1] = 15.
    assert motor.trim(kernel, taps, raw, np.zeros(3), np.ones(3))[0] == 0.


def test_causal_limit_first_hold_and_public_prefix():
    kernel = np.zeros((4, 3, 8))
    kernel[:, :, 2] = 1.
    prep = np.zeros((7, 3)), np.zeros((7, 3))
    a = motor.Horizon(kernel, kernel[0])
    a.reset(prep)
    first = []
    for x in [4., 8., 0., 0.]:
        first.append(a.act(np.zeros(3), np.full(3, x)))
    np.testing.assert_array_equal(first[-1], np.zeros(3))
    assert abs(first[-2]).max() <= 4
    b = motor.Horizon(kernel, kernel[0])
    b.reset(prep)
    for i, x in enumerate([4., 8.]):
        np.testing.assert_array_equal(b.act(np.zeros(3), np.full(3, x)), first[i])
        np.testing.assert_array_equal(b.forecasts[i], a.forecasts[i])
    b.act(np.ones(3), np.full(3, 2.))
    np.testing.assert_array_equal(b.forecasts[1], a.forecasts[1])


def test_flex_with_zero_mix_reduces_to_primary_response():
    rng = np.random.default_rng(77)
    law = dict(lag=np.array([0, 1, 2]), gain=np.ones(3), slack=np.zeros(3),
               speed=np.full(3, 8.), omega=np.ones(3), decay=np.full(3, .8))
    tape = np.ones((5, 3, 3))
    _, f, z = challenge.flex(rng)
    y = challenge.replay(law, (np.zeros(3), f, z), tape)
    np.testing.assert_allclose(y[1:5, :, 0], y[2:, :, 1])
    np.testing.assert_allclose(y[1:4, :, 0], y[3:, :, 2])
    assert not np.allclose(y, challenge.replay(law, (np.ones(3), f, z), tape))


def test_source_pins_and_weight_provenance():
    challenge.verify()
    models = trial.source.read(trial.source.PREVIOUS)["models"]
    with ZipFile(ROOT/"travel-reader.pyz") as z:
        assert set(z.namelist()) == {"__main__.py", "reader/__init__.py", "reader/weights.json",
                                     "reader/movement_horizon_monitor.py", "reader/response_library.py",
                                     "reader/movement_horizon_reader.py"}
        weights = json.loads(z.read("reader/weights.json"))
        assert set(weights) == {"broad", "goal"} and weights["broad"] == models["broad"]
        np.testing.assert_array_equal(weights["goal"], np.mean(models["narrow"], axis=0))
        for k in z.namelist():
            if k.endswith(".py") and "__" not in k:
                assert z.read(k) == (Path("scripts/continual") / Path(k).name).read_bytes()


def test_offline_reader_in_isolation(tmp_path):
    cmd = [sys.executable, "-I", str((ROOT/"travel-reader.pyz").resolve())]
    example = subprocess.check_output([*cmd, "--example"], cwd=tmp_path)
    assert json.loads(example) == reader.example()
    path = tmp_path / "movement.json"
    path.write_bytes(example)
    first = json.loads(subprocess.check_output([*cmd, "--input", str(path)], cwd=tmp_path))
    data = reader.example()
    data["movements"][0]["encoders"][-1] = [100, 100, 100]
    path.write_text(json.dumps(data))
    second = json.loads(subprocess.check_output([*cmd, "--input", str(path)], cwd=tmp_path))
    assert first == second and first["roles"] == list(desk.ROLES)
    assert len(first["movements"][0]["forecasts"]) == 4
    for invalid in ([[1, 2, 3.5]], [[0, 0]], [[1, np.nan, 0]]):
        with pytest.raises(ValueError):
            reader.counts(invalid)


@pytest.mark.parametrize("stage", ["pilot", "test", "challenge"])
def test_replay_limits_omissions_and_hold_boundaries(stage):
    path = ROOT/(stage+".json.gz")
    d = trial.source.read(path)
    report = (json.loads((ROOT/"audit.json").read_text()) if stage == "challenge"
              else json.loads((ROOT/"summary.json").read_text())[stage])
    assert report["digest"] == trial.source.digest(path)
    assert len(d["rows"]) == 192 and d["roles"] == report["roles"]
    if stage == "test":
        assert d["previous"] == trial.source.digest(ROOT/"pilot.json.gz")
    if stage == "pilot":
        previous = trial.source.read(trial.ARCHIVE)["panels"]["brake"]
        assert trial.gate(d["rows"])["passed"]
    else:
        assert {r["cut"] for r in d["rows"]} == set(range(6, 16))
        assert {r["period"] for r in d["rows"]} == {0, 3, 4, 7}
    travel, errors = [], []
    for i, r in enumerate(d["rows"]):
        u, q, y, target = (np.asarray(r[k]) for k in ("u", "q", "actual", "target"))
        n = r["cut"]
        assert len(u) == n+15 and not u[n+1:].any()
        assert abs(u).max() <= 8 and abs(u.cumsum(0)).max() <= 34
        assert abs(np.diff(u, axis=0, prepend=0.)).max() <= 4
        cost = (u*u).sum(-1).cumsum(0) + (np.maximum(abs(u)-4., 0.)**2).sum(-1)
        assert (cost[:, 1:] <= cost[:, :1]).all()
        np.testing.assert_array_equal(q, np.floor(y+.5))
        if stage == "pilot":
            np.testing.assert_array_equal(u[:, :2], np.array(previous[i]["u"])[:, [0, 2]])
        np.testing.assert_array_equal(np.asarray(r["correction"])[n:], 0.)
        travel.append(abs(np.diff(y[n:], axis=0)).sum(0).max(1))
        errors.append(abs(q[1:] - target[:, None]).mean((0, 2)))
    all_rows = report["stats"]["all"]
    np.testing.assert_allclose(all_rows["full"], np.mean(errors, 0))
    np.testing.assert_allclose(all_rows["measured"]["travel"], np.mean(travel, 0))
    per_history = np.asarray(travel).reshape(24, 8, -1).mean(1)
    omit = (per_history.sum(0)-per_history)/23.
    np.testing.assert_allclose((omit-omit[:, 2:3]).min(0), all_rows["travel_paired"]["omit"],
                               atol=1.e-10)


def test_calibration_uses_only_previous_integer_receipts():
    pilot = trial.source.read(ROOT/"pilot.json.gz")["rows"]
    expected = audit.calibration(pilot)
    for r in pilot:
        del r["actual"]
    np.testing.assert_array_equal(expected, audit.calibration(pilot))
    np.testing.assert_array_equal(expected, json.loads((ROOT/"audit.json").read_text())["warnings"]["margin"])


def test_desk_observed_horizons_and_order():
    reports = json.loads((ROOT/"audit.json").read_text())["desk"]
    raw = trial.source.read(trial.source.PREVIOUS)["desk"]["rows"]
    for movement, result in zip(raw, reports["rows"], strict=True):
        q, u = np.array(movement["q"]), np.array(movement["u"])
        j = result["last"]
        assert u[j].any() and not u[j+1:].any()
        for k in desk.HORIZONS:
            if j+k > len(u):
                assert str(k) not in result["grades"]
                continue
            actual = abs(np.diff(q[j:j+k+1], axis=0)).sum(0).max()
            assert result["grades"][str(k)]["actual"] == actual
    assert reports["stats"]["all"]["3"]["missing"] == [45, 55]
