"""CL2043. Public evidence, fixed limits, learning, motion and score checks."""
import json
import numpy as np
import pytest

from scripts.continual import response_smooth43 as motor
from scripts.continual import response_smooth43_bank as bank
from scripts.continual import response_smooth43_practice as training
from scripts.continual import response_smooth43_screen as screen
from scripts.continual import response_smooth43_report as report


def test_repetition_decay_and_reset():
    state = np.zeros(2)
    state = motor.missing(state, np.array([False, True]))
    np.testing.assert_array_equal(state, [.5, 0.])
    state = motor.missing(state, np.array([False, False]))
    np.testing.assert_array_equal(state, [.75, .5])
    np.testing.assert_array_equal(motor.missing(state, np.ones(2, bool)), np.zeros(2))


def test_baseline_and_branch_removal():
    rng = np.random.default_rng(43)
    p, theta = screen.models()
    x = [rng.normal(size=(8, 36)), *[rng.normal(size=(8, 3)) for _ in range(4)],
         rng.normal(size=8), rng.normal(size=8)]
    fresh = np.zeros(8)
    old = motor.original.modify(p, fresh, *x)
    for mode in ("unconditional", "repeated"):
        np.testing.assert_array_equal(motor.modify(theta, fresh, p, *x, mode), old)
    np.testing.assert_array_equal(motor.modify(theta, fresh, p, *x), motor.modify(theta, fresh, p, *x, "adjusted"))
    repeat = np.full(8, .875)
    changed = motor.modify(theta, repeat, p, *x)
    assert not np.array_equal(changed, old)
    zero = motor.modify(np.zeros_like(theta), repeat, p, *x)
    np.testing.assert_array_equal(zero, .5*old)
    np.testing.assert_array_equal(motor.modify(theta, repeat, p, *x, "stock"), x[0])
    with pytest.raises(ValueError):
        motor.modify(theta, repeat, p, *x, "true_speed")


def test_paired_cold_offers_and_draws():
    current = bank.prior.live.prior.player("curve")
    with np.load(bank.ROOT/"fit.npz", allow_pickle=False) as fit:
        draws = fit["draws"]
        assert draws.shape == (168, 32)
        np.testing.assert_array_equal(fit["means"][0], np.zeros(motor.DIM))
    for body in bank.BODIES:
        x = bank.read("practice", body)
        assert np.all(x.dropped[draws].sum(axis=1) == 8)
        assert (x.weights[x.dropped] == current.weights()).all()
        assert (x.state[x.dropped] == current.estimate().values()).all()
        assert not np.intersect1d(x.seed, bank.read("screen", body).seed).size
        assert np.all(x.dropped.reshape(-1, 8).sum(axis=1) == 2)
        assert not x.timing.any()
    a, b = [bank.read("practice", name) for name in bank.BODIES]
    np.testing.assert_array_equal(a.dropped, b.dropped)
    np.testing.assert_array_equal(a.noise, b.noise)
    np.testing.assert_array_equal(a.params[:, 107:], b.params[:, 107:])
    assert np.any(a.state != b.state)


@pytest.mark.parametrize("body", bank.BODIES)
def test_reissue_and_travel(body):
    x = bank.read("pilot", body).take(np.arange(14))
    p, theta = screen.models()
    rows = training.verify(x, body, p, theta, "full")
    assert np.all(rows[:, 8] >= 0.)
    assert np.all(rows[:, 2] <= rows[:, 1])
    assert np.all(rows[:, 1] <= rows[:, 3])


def test_batched_multiple_motor_parity():
    body = "train"
    data = bank.read("pilot", body)
    x = data.take(np.arange(12))
    p, theta = screen.models()
    trial = np.stack([theta, theta*.75, np.zeros(motor.DIM)])
    expected = np.vstack([training.play(x, body, p, w) for w in trial])
    batch = data.take(np.tile(np.arange(12), len(trial)))
    result = training.play(batch, body, p, np.repeat(trial, 12, axis=0))
    np.testing.assert_array_equal(result, expected)


def test_screen_exact():
    with np.load(bank.ROOT/"screen-out.npz", allow_pickle=False) as x:
        fresh = screen.review(x)
    assert json.loads((bank.ROOT/"screen.json").read_bytes()) == fresh
    assert fresh["paired"]


def test_invalid_readout_rejected():
    from scripts.continual import response_smooth43_live as live
    p, theta = screen.models()
    base = live.live.prior.player("curve")
    gains, cues = live.live.coefficients("side")
    agent = live.Session(base.weights(), gains, base.estimate().values(), cues=cues)
    with pytest.raises(ValueError):
        agent.attach(p, theta[:-1], "full")
    with pytest.raises(ValueError):
        agent.attach(p, theta, "hidden")
    theta[-1] = np.inf
    with pytest.raises(ValueError):
        agent.attach(p, theta, "full")


@pytest.mark.parametrize("body", ("test", "desk"))
def test_frozen_and_online_updates_use_earlier_readings(body):
    from scripts.continual import response_smooth43_live as live
    histories, count = report.read(body)
    assert 0 < count <= 192*len(live.ROLES)
    for name, (control, updates) in live.ROLES.items():
        for i in range(24):
            estimator = live.live.prior.player("curve")
            for row in histories[name][i::24]:
                if row["j"] == 0:
                    assert row["command"] == histories[control][i]["command"]
                assert row["before"] == estimator.save()
                if updates:
                    estimator = live.live.prior.advance(estimator, {"reading": row["reading"]})
                assert row["after"] == estimator.save()


@pytest.mark.parametrize("body", ("test", "desk"))
def test_limits_and_effect_only_after_repeat(body):
    histories, _ = report.read(body)
    changed = 0
    for x, y in zip(histories["repeated_frozen"], histories["unconditional_frozen"], strict=True):
        at = report.grade.divergence(x, y)
        if at is not None:
            changed += 1
            assert any(x["repetition"][:at-x["start"]+1])
            assert x["repetition"][at-x["start"]] == y["repetition"][at-y["start"]]
            assert x["observed_pitch"][:at+1] == y["observed_pitch"][:at+1]
    assert changed > 0
    for rows in histories.values():
        for r in rows:
            u = np.array(r["command"])
            assert not u[:, [0, 4]].any()
            assert np.max(np.abs(u)) <= 34.
            assert not np.diff(u[max(0, r["end"]-1):], axis=0).any()
            rates = np.diff(u[:r["end"]], axis=0, prepend=0.)
            assert (np.abs(rates) <= 8.).all()
            assert (np.abs(np.diff(rates, axis=0, prepend=0.)) <= 4.).all()


def test_regrading_and_decision():
    saved = json.loads((bank.ROOT/"summary.json").read_bytes())
    for body, rows in saved["panels"].items():
        assert report.evaluate(body) == rows
    assert report.decision(saved["panels"]) == saved["decision"]


def test_recovery_attribution_sums_to_frozen_difference():
    saved = json.loads((bank.ROOT/"summary.json").read_bytes())
    for panel in saved["panels"].values():
        groups = panel["recovery"].values()
        difference = panel["comparisons"]["repeated_frozen"]["unconditional_frozen"]["combined"]
        assert sum(row["n"] for row in groups) == 192
        assert sum(row["gained"] for row in groups) == difference["gained"][1]
        assert sum(row["lost"] for row in groups) == difference["lost"][1]
