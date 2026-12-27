"""CL1936. A shared motor readout of causal, retained joint evidence."""
import json

import numpy as np
import pytest

from scripts.continual import motor_expression as motor
from scripts.continual import motor_expression_trial as trial
from scripts.continual import body_surprise_action as prior
from scripts.continual import split_load_trial as source


def test_original_coefficients_recover_previous_projection():
    rng = np.random.default_rng(97)
    zero = np.zeros(3)
    for _ in range(70):
        position = rng.integers(-12, 13, 3).astype(float)
        previous = rng.integers(-8, 9, 3).astype(float)
        raw = rng.integers(-8, 9, 3).astype(float)
        before = rng.integers(-8, 9, 3).astype(float)
        reference = rng.integers(-20, 21, 3).astype(float)
        bias = rng.uniform(-8., 8., 3)
        balance = rng.uniform(0., 5.)+prior.charge(np.maximum(abs(previous)-4., 0.))
        expected = prior.correction(raw, previous, position, zero, reference, bias, balance)
        got = motor.move(motor.ORIGINAL, raw, zero, previous, before, position, zero,
                         reference, bias, balance)
        np.testing.assert_array_equal(got, expected)


def test_batch_and_individual_outputs_identical():
    rng = np.random.default_rng(25)
    w = rng.normal(size=(8, 6))
    raw = np.array([7., -6., 1.])
    last = np.array([4., -4., 0.])
    args = (raw, last, last, np.zeros(3), last, np.ones(3), last+1., last, 30.)
    one = np.stack([motor.move(v, *args) for v in w])
    many = motor.move(w[:, None, :], *args)
    np.testing.assert_array_equal(one, many)


def test_zero_bias_and_gap_disable_speed_terms():
    request = np.array([2., -2., 1.])
    z = np.zeros(3)
    v = motor.move(np.full(6, 4.), z+1., request, request, z, z, z, z, z, 0.)
    np.testing.assert_array_equal(v, z+1.)


def test_prediction_prior_unchanged_until_receipt():
    prior_state = source.old.prior(np.zeros((4, 3, 8)))
    m = motor.split_load.JointMemory(prior_state)
    f = motor.Forecast()
    m.begin()
    r = f.predict(m, [1., 0., 1.])
    assert not f.mean.any()
    with pytest.raises(RuntimeError):
        f.predict(m, [1., 2., 3.])
    f.observe(m, [1., 2., 3.])
    assert f.mean[0].any() and not f.mean[1:].any()
    np.testing.assert_array_equal(r["corrected"], r["change"])
    with pytest.raises(RuntimeError):
        f.observe(m, [1., 0., 0.])


def test_carry_sensor_does_not_rewrite_latent_state():
    rng = np.random.default_rng(272)
    prior_state = source.old.prior(rng.normal(size=(3, 3, 8)))
    a, b = [motor.split_load.JointMemory(prior_state) for _ in range(2)]
    f = motor.Forecast()
    for _ in range(3):
        a.begin()
        b.begin()
        for _ in range(11):
            u, y = rng.normal(size=(2, 3))
            v = f.predict(a, u)
            np.testing.assert_array_equal(v["level"], b.predict(u))
            b.observe(y)
            f.observe(a, y)
        a.finish()
        b.finish()
        np.testing.assert_array_equal(a.estimate(), b.estimate())


@pytest.fixture(scope="module")
def records():
    return source.read(trial.TRIALS)


def test_roster_and_silent_control(records):
    for panel, rows in records["panels"].items():
        assert len(rows) == 96
        for task in "TB":
            assert len({r["key"] for r in rows if r["task"] == task}) == 48
        for j in range(0, 96, 6):
            block = rows[j:j+6]
            assert "".join(r["body"] for r in block) == "AABBAA"
            assert "".join(r["task"] for r in block) == trial.MODES[(j//6) % 2]
        u = np.array([r["u"] for r in rows])
        np.testing.assert_array_equal(u[:, :, 0], u[:, :, trial.ROLES.index("silent")])
        if panel == "absent":
            goal = np.array([r["target"] for r in rows])
            np.testing.assert_array_equal(np.array([r["q"] for r in rows])[:, :, 0], goal)


def test_first_transfer_continues_only_shared_memory_and_first_load_is_invisible(records):
    idx = {name: i for i, name in enumerate(trial.ROLES)}
    primary = records["panels"]["stable"]
    for group in records["panels"].values():
        for j in range(0, 96, 6):
            np.testing.assert_array_equal(group[j]["u"][0], primary[j]["u"][0])
            u = np.array(group[j]["u"])[:, idx["full"]]
            for role in ("reset", "latest", "isolated", "first_only"):
                np.testing.assert_array_equal(u, np.array(group[j]["u"])[:, idx[role]])
            later = np.array(group[j+1]["u"])
            np.testing.assert_array_equal(later[:, idx["reset"]], later[:, idx["isolated"]])
            np.testing.assert_array_equal(later[:, idx["full"]], later[:, idx["first_only"]])
    late, absent = [records["panels"][p] for p in ("late", "absent")]
    for j in range(0, 96, 6):
        np.testing.assert_array_equal(late[j]["u"][:3], absent[j]["u"][:3])
        np.testing.assert_array_equal(late[j]["q"][:3], absent[j]["q"][:3])


def test_caps_stop_and_replay(records):
    for panel, rows in records["panels"].items():
        u = np.array([r["u"] for r in rows])
        assert abs(u).max() <= 8 and abs(np.diff(u, axis=1)).max() <= 4
        assert abs(u.cumsum(1)).max() <= 34
        np.testing.assert_array_equal(u[:, 16], np.sign(u[:, 15])*np.maximum(0., abs(u[:, 15])-4.))
        assert not u[:, 17:].any()
        energy = (u**2).sum(-1).cumsum(1)+(np.maximum(0., abs(u)-4.)**2).sum(-1)
        assert np.all(energy <= energy[:, :, :1])
        if panel != "late":
            for r in rows[::11]:
                issued = np.vstack([np.array(r["nominal"])[:8], np.array(r["u"])[:, 1]])
                q = source.trial.plant({k: np.array(v) for k, v in r["law"].items()},
                                       issued, r["delay"], np.array(r["load"]))
                np.testing.assert_array_equal(q[8:], np.array(r["q"])[:, 1])


def test_desk_predictions_match_position_baseline_and_scores_reproduce(records):
    reference = source.read(source.RESULT)["desk"]
    for row, prior_row in zip(records["desk"], reference, strict=True):
        np.testing.assert_array_equal(row["predictions"]["carry_level"],
                                      prior_row["predictions"]["full"])
    score = trial.summarize(records)
    assert json.loads(source.trial.encode(score)) == json.loads(trial.SUMMARY.read_text())


def test_crossed_conditions_no_reuse_and_inactive_sources(records):
    stable = records["panels"]["stable"]
    practiced = {np.array(r["u"])[:, 0].tobytes() for r in records["practice"]}
    for name, rows in records["panels"].items():
        for a, b in zip(stable, rows, strict=True):
            for k in ("law", "key", "order", "nominal", "target", "delay"):
                assert a[k] == b[k]
            assert np.array(a["u"])[:, 0].tobytes() not in practiced
        quiet = [r for r in rows if not np.any(r["requested"])]
        assert len(quiet) == 2
        for r in quiet:
            assert r["key"].endswith("active-10.json.gz")
            assert not np.any(np.array(r["u"])[1:])


def test_desk_replay_and_audit():
    from scripts.continual import motor_expression_desk as check
    controls = check.run()
    assert json.loads(source.trial.encode(controls)) == json.loads(check.OUT.read_text())
