"""Predict before seeing outcomes. Require physical continuity and actual corrections."""
import gzip
import json

import numpy as np
import pytest

from scripts.continual import body_surprise as model
from scripts.continual import body_surprise_action as action
from scripts.continual import body_surprise_trials as trials


def practice():
    return np.broadcast_to(np.eye(8)[:3, None, :], (3, 3, 8)).copy()


def tape():
    rng = np.random.default_rng(40)
    u = rng.integers(-3, 4, size=(18, 3)).astype(float)
    q = np.vstack([np.zeros(3), np.cumsum(np.roll(u, 1, axis=0), axis=0)])
    return u, q


def test_extended_prior_is_not_a_hard_delay():
    p = model.prior(practice())
    assert p.mean[0, 0] == pytest.approx(1./6.)
    assert p.mean[0, 4] == pytest.approx(1./12.)
    assert p.mean[0, 7] == 0.
    np.testing.assert_array_equal(p.covariance[:, :8, 8:], 0.)
    assert np.linalg.eigvalsh(p.covariance).min() > 0.
    np.testing.assert_array_equal(model.prior(practice(), onset=False).covariance[:, 8:], 0.)


def test_joint_posterior_matches_batch_regularized_fit():
    initial = model.prior(practice())
    actor = model.Memory(initial)
    actor.begin()
    u, q = tape()
    X = []
    for i, step in enumerate(u):
        actor.predict(step, active=i >= 3)
        X.append(actor.x.copy())
        actor.observe(q[i+1]-q[i])
    for axis in range(3):
        x = np.array(X)[:, axis, :]
        y = np.diff(q[:, axis])
        p = np.linalg.inv(initial.covariance[axis])
        b = np.linalg.solve(p+x.T@x/model.NOISE**2,
                            p@initial.mean[axis]+x.T@y/model.NOISE**2)
        np.testing.assert_allclose(actor.estimate()[axis], b, atol=1.e-10)
    np.testing.assert_array_equal(np.array(X)[:3, :, 8:], 0.)
    np.testing.assert_array_equal(np.array(X)[3:11, 0, 8:], np.eye(8))
    np.testing.assert_array_equal(np.array(X)[11:, :, 8:], 0.)


def test_writes_carried_through_activation_without_restarting_history():
    p = model.prior(practice())
    a = model.Memory(p)
    a.begin()
    a.predict([1., 2., 3.], active=False)
    a.observe([0., 0., 0.])
    a.predict([0., 0., 0.])
    np.testing.assert_array_equal(a.x[:, 1], [1., 2., 3.])
    np.testing.assert_array_equal(a.x[:, 8], 1.)


def test_horizon_keeps_start_term_separate_from_command_taps():
    w = np.arange(48).reshape(3, 16)
    f = np.zeros_like(w)
    f[:, 0], f[:, 7], f[:, 9] = 2, 3, 1
    p = model.forecast(w, f)
    np.testing.assert_array_equal(p[0], 2*w[:, 0]+3*w[:, 7]+w[:, 9])
    np.testing.assert_array_equal(p[1]-p[0], 2*w[:, 1]+w[:, 10])


def test_refuse_duplicate_or_missing_receipts():
    m = model.Memory(model.prior(practice()))
    with pytest.raises(RuntimeError):
        m.predict([0.]*3)
    m.begin()
    with pytest.raises(RuntimeError):
        m.observe([0.]*3)
    m.predict([0.]*3)
    with pytest.raises(RuntimeError):
        m.predict([0.]*3)
    with pytest.raises(RuntimeError):
        m.finish()
    with pytest.raises(ValueError):
        m.observe([np.inf]*3)
    m.observe([0.]*3)
    with pytest.raises(ValueError):
        m.predict([0.]*3, active=False)
    m.finish()


def test_predictions_precede_next_outcome_and_never_see_future_actions():
    u, q = tape()
    prior = model.prior(practice())
    a, b = model.Memory(prior), model.Memory(prior)
    for actor in (a, b):
        trials.rollout(actor, u, q, 3)
    x = trials.rollout(a, u, q, 3, True)
    u[9:] *= -1
    q[9:] += 3.
    y = trials.rollout(b, u, q, 3, True)
    for key in ("p", "frozen", "shifted"):
        np.testing.assert_array_equal(x[key][:6], y[key][:6])
    assert not np.array_equal(x["p"][6:], y["p"][6:])


def test_unselected_memory_cannot_be_mutated_by_candidate():
    p = model.prior(practice())
    m = model.Memory(p)
    u, q = tape()
    trials.rollout(m, u, q, 3)
    old = m.bank[0][1]
    w, cov = old.mean.copy(), old.covariance.copy()
    m.begin()
    m.predict(u[0])
    m.observe([20., 1., 0.])
    np.testing.assert_array_equal(old.mean, w)
    np.testing.assert_array_equal(old.covariance, cov)
    assert m.keys == [0, 1]


def test_prior_mass_and_reset():
    p = model.prior(practice())
    u, q = tape()
    for mode, expected in (("full", [.7, .3]), ("reset", [1.]), ("pooled", [1.])):
        m = model.Memory(p, mode)
        trials.rollout(m, u, q, 3)
        m.begin()
        np.testing.assert_allclose(model.weights(m.log_mass), expected)


def test_hold_receipt_overrides_nonzero_bounded_reference_braking():
    actor = action.Compensator(None, "endpoint")
    actor.endpoint = np.array([-4., 4., 0.])
    actor.begin(np.zeros((1, 3)), np.zeros((2, 3)))
    for step in (4., 8.):
        actor.act([step, -step, step])
        actor.receive(np.zeros(3))
    old = actor.previous
    brake = actor.act([4., -4., 4.], holding=True)
    np.testing.assert_array_equal(brake, np.sign(old)*np.maximum(0., abs(old)-4.))
    actor.receive(np.zeros(3))
    np.testing.assert_array_equal(actor.act(np.zeros(3), holding=True), 0.)


def test_bounds_and_no_excess_at_any_prefix():
    rng = np.random.default_rng(85)
    for _ in range(10):
        u = trials.commands(rng.normal(size=(8, 3))*4.,
                            np.vstack([rng.normal(size=(16, 3))*4., np.zeros((15, 3))]))
        q = trials.plant(dict(omega=np.ones(3), decay=np.ones(3)*.5, gain=np.ones(3),
                              lag=np.ones(3, int), slack=np.ones(3), speed=np.ones(3)*8.),
                         u, 2, np.ones(3)*4.)
        actor = action.Compensator(model.prior(practice()))
        actor.begin(u[:8], q[:9])
        issued = []
        for i, raw in enumerate(u[8:]):
            step = actor.act(raw, holding=i >= 16)
            assert actor.balance >= 0.
            actor.receive(q[i+9])
            issued.append(step)
        actor.end()
        writes = np.vstack([u[:8], issued])
        assert np.max(abs(writes.cumsum(0))) <= 34
        assert np.max(abs(writes)) <= 8
        assert np.max(abs(np.diff(writes, axis=0))) <= 4
        np.testing.assert_array_equal(writes[25:], 0.)


@pytest.fixture(scope="module")
def played():
    return json.loads(gzip.decompress((trials.ROOT/"play.json.gz").read_bytes()))


def test_applied_load_never_visible_in_first_choice(played):
    a, b = played["panels"]["delayed"], played["panels"]["combined"]
    for j in range(0, len(a), 6):
        assert a[j]["u"][0] == b[j]["u"][0]
        assert a[j]["q"][0] == b[j]["q"][0]
        assert a[j]["opening"] == b[j]["opening"]
        assert a[j]["target"] == b[j]["target"]
        assert a[j]["q"][1] != b[j]["q"][1]


def test_stable_and_reversed_share_first_exposure(played):
    stable, flipped = played["panels"]["combined"], played["panels"]["reversed"]
    for j in range(0, len(stable), 6):
        assert stable[j] == flipped[j]
        np.testing.assert_array_equal(stable[j+1]["load"], -np.array(flipped[j+1]["load"]))
        assert stable[j+1]["u"][0] == flipped[j+1]["u"][0]


def test_mandatory_brake_each_role_and_unloaded_trajectory(played):
    for name, rows in played["panels"].items():
        u = np.array([r["u"] for r in rows])
        np.testing.assert_array_equal(u[:, 16], np.sign(u[:, 15])*np.maximum(0., abs(u[:, 15])-4.))
        np.testing.assert_array_equal(u[:, 17:], 0.)
        if name in ("ordinary", "delayed"):
            np.testing.assert_array_equal(np.array([r["q"] for r in rows])[:, :, 0],
                                          [r["target"] for r in rows])


def test_independent_timing_and_target_reconstruction(played):
    for row in played["panels"]["combined"][::11]:
        raw = np.array(row["u"])[:, 0]
        u = np.vstack([row["prefix"], raw])
        law = {k: np.array(v) for k, v in row["law"].items()}
        expected = trials.plant(law, u, row["delay"], np.zeros(3))
        np.testing.assert_array_equal(row["target"], expected[8:])
        q = np.asarray(row["q"])
        for j in range(len(played["roles"])):
            issued = np.vstack([row["prefix"], np.array(row["u"])[:, j]])
            y = trials.plant(law, issued, row["delay"], np.array(row["load"]))
            np.testing.assert_array_equal(q[:, j], y[8:])


def test_tracking_and_threshold_accounting(played):
    stats = json.loads((trials.ROOT/"movement.json").read_bytes())["stats"]
    for key, rows in played["panels"].items():
        q = np.asarray([r["q"] for r in rows])
        target = np.asarray([r["target"] for r in rows])
        errors = abs(q[:, 1:]-target[:, 1:, None]).mean((1, 3))
        active = errors[:, played["roles"].index("full")] <= 2.
        for j, role in enumerate(played["roles"]):
            good = errors[:, j] <= 2.
            record = stats[key]["all"][role]
            assert errors[:, j].mean() == pytest.approx(record["full"])
            assert record["gained"] == sum(active & ~good)
            assert record["displaced"] == sum(good & ~active)
            assert record["changed"] <= len(rows)


def test_desk_forecasts_reproduce_absolute_errors():
    results = json.loads(gzip.decompress((trials.ROOT/"results.json.gz").read_bytes()))
    stats = json.loads((trials.ROOT/"summary.json").read_bytes())
    rows = results["desk"][10:]
    for name in rows[0]["predictions"]:
        for horizon in (1, 2):
            errors = []
            for row in rows:
                q = np.array(row["q"])
                delta = q[horizon:horizon+5]-q[:5]
                p = np.asarray(row["predictions"][name])[:5, horizon-1]
                errors.extend(abs(delta-p))
            assert np.mean(errors) == pytest.approx(stats["desk"]["later"][str(horizon)][name]["early"])
