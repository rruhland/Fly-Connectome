"""CL1928. Check recurrence, marginalization, causal inputs and the paired design."""
from itertools import product
import json

import numpy as np
import pytest

from scripts.continual import body_surprise as baseline
from scripts.continual import split_load as m
from scripts.continual import split_load_trial as study


def memory(mode="full"):
    example = np.broadcast_to(np.eye(8)[:3, None], (3, 3, 8))
    return m.JointMemory(baseline.prior(example), mode)


def test_body_probability_integrates_axis_combinations():
    rng = np.random.default_rng(8)
    probability = rng.uniform(.03, .99, (2, 4, 3))
    per_axis, evidence = m.marginal(np.log(probability))
    for j, axis in enumerate(probability):
        exact = np.array([np.prod(axis[list(indices), range(3)])
                          for indices in product(range(4), repeat=3)])
        assert np.exp(evidence[j]) == pytest.approx(exact.sum())
        np.testing.assert_allclose(per_axis[j, :, 0], exact.reshape(4, -1).sum(1)/exact.sum())


def test_regression_matches_batch_and_preserves_preparation():
    a = memory()
    rng = np.random.default_rng(6)
    a.begin()
    x, y = [], []
    for j in range(20):
        a.predict(rng.integers(-2, 3, 3), active=j >= 4)
        a.observe(rng.normal(size=3))
        x.append(a.x.copy())
        y.append(a.q.copy())
    x, y = np.array(x), np.array(y)
    np.testing.assert_array_equal(x[:7, 0, -1], [0., 0., 0., 0., .5, 1., 1.])
    np.testing.assert_array_equal(x[4, :, 1], x[3, :, 0])
    for j in range(3):
        design = x[:, j]
        p = np.linalg.inv(a.initial.covariance[j])
        expected = np.linalg.solve(p+design.T@design, p@a.initial.mean[j]+design.T@y[:, j])
        np.testing.assert_allclose(expected, a.w[0, 3, j], atol=1.e-10)


def test_load_sign_revisable_on_only_one_axis():
    a = memory()
    for sign in ([1, 1, 1], [-1, 1, 1]):
        a.begin()
        for j in range(13):
            a.predict(np.zeros(3))
            a.observe(np.array(sign)*2. if j < 2 else np.zeros(3))
        a.finish()
    assert a.load_p[0, 1, 0] > a.load_p[0, 0, 0]
    assert a.load_p[0, 0, 1] > a.load_p[0, 1, 1]
    np.testing.assert_array_equal(np.sign(a.estimate()[:, -1]), [-1, 1, 1])
    for item in a.bank:
        assert np.linalg.eigvalsh(item.covariance).min() >= -1.e-10


def test_invalid_order_and_bad_input_rejected():
    a = memory()
    with pytest.raises(RuntimeError):
        a.observe([1]*3)
    a.begin()
    with pytest.raises(ValueError):
        a.predict([np.nan]*3)
    a.predict([0]*3)
    with pytest.raises(RuntimeError):
        a.predict([0]*3)
    with pytest.raises(RuntimeError):
        a.finish()
    a.observe([0]*3)
    with pytest.raises(RuntimeError):
        a.predict([0]*3, active=False)


@pytest.fixture(scope="module")
def records():
    study.verify()
    return study.read(study.RESULT)


def test_first_exposure_is_blind(records):
    panels = records["panels"]
    for start in range(0, 84, 7):
        first = panels["stable"][start]
        assert first == panels["reversed"][start]
        for rows in panels.values():
            assert rows[start]["u"][0] == first["u"][0]
            assert rows[start]["opening"] == first["opening"]
            assert rows[start]["q"][0] == first["q"][0]
            assert rows[start]["target"] == first["target"]
        assert panels["stable"][start+1]["u"][0] == panels["reversed"][start+1]["u"][0]


def test_exact_probe_and_skip_storage_control(records):
    idx = [study.ROLES.index(k) for k in ("full", "skip_bounce")]
    for panel, rows in records["panels"].items():
        assert sorted(r["key"] for r in rows if r["task"] == "B") == sorted(
            f"bounce-{i}" for i in range(24))
        for j in range(0, len(rows), 7):
            for k in ("law", "prefix", "key", "target", "load", "delay"):
                assert rows[j][k] == rows[j+6][k]
            for a in (rows[j], rows[j+1]):
                u = np.array(a["u"])
                np.testing.assert_array_equal(u[:, idx[0]], u[:, idx[1]])
        if panel == "absent":
            np.testing.assert_array_equal(np.array([r["q"] for r in rows])[:, :, 0],
                                          [r["target"] for r in rows])


def test_hold_and_active_limits(records):
    for rows in records["panels"].values():
        u = np.array([r["u"] for r in rows])
        energy = (u*u).sum(-1).cumsum(1)+(np.maximum(0., abs(u)-4.)**2).sum(-1)
        assert np.all(energy <= energy[:, :, :1])
        assert np.max(abs(u)) <= 8
        assert np.max(abs(np.diff(u, axis=1))) <= 4
        np.testing.assert_array_equal(u[:, 16], np.sign(u[:, 15])*np.maximum(0., abs(u[:, 15])-4.))
        assert not u[:, 17:].any()


def test_reproduce_summary_and_desk_roster(records):
    assert [r["id"] for r in records["desk"]] == list(range(41, 59))
    report = study.summarize(records)
    assert json.loads(study.trial.encode(report)) == json.loads(study.SUMMARY.read_text())
    assert report["desk"]["51_58"]["cl1867"]["early"] == pytest.approx(.838, abs=.0005)


def test_mixing_uses_only_prior_errors_and_no_preparation_loss():
    from scripts.continual.split_load_blend import Blend
    a = Blend(baseline.prior(np.zeros((1, 3, 8))), "full")
    a.begin()
    for j in range(-2, 8):
        before = a.power()
        pred = a.predict([1, 1, 1], active=j >= 0)
        np.testing.assert_allclose(pred, before*a.pair[0]+(1.-before)*a.pair[1])
        old = a.cost.copy()
        delta = np.array([1, 0, -1])
        a.observe(delta)
        if 0 <= j < 5:
            np.testing.assert_allclose(a.cost, old+abs(a.pair-delta))
        else:
            np.testing.assert_array_equal(a.cost, old)
    a.finish()
    w = a.power()
    a.begin()
    np.testing.assert_array_equal(w, a.power())


def test_blended_replay_and_same_causal_weighted_desk_forecasts(records):
    from scripts.continual import split_load_blend as blend
    mixed = study.read(blend.RESULT)
    for name, group in mixed["panels"].items():
        for row, raw in zip(group, records["panels"][name], strict=True):
            np.testing.assert_array_equal(np.array(row["q"])[:, 0], np.array(raw["q"])[:, 0])
            np.testing.assert_array_equal(row["weights"][1], .5)
    for r, raw in zip(mixed["desk"], records["desk"], strict=True):
        p, q = (np.array(raw["predictions"][k]) for k in ("full", "cl1867"))
        w = np.array(r["weights"]["full"])
        z = w[np.minimum(5, np.arange(len(p)))]
        np.testing.assert_allclose(z*p + (1.-z)*q, r["predictions"]["full"], atol=1.e-12)
    assert json.loads(study.trial.encode(blend.report(mixed))) == json.loads(blend.SUMMARY.read_text())


def test_delayed_credit_uses_final_receipts_once_per_movement():
    from scripts.continual import split_load_blend as blend
    from scripts.continual import split_load_delayed as delayed
    a = study.read(delayed.RESULT)
    b = study.read(blend.RESULT)
    for panel, group in a["panels"].items():
        prior = np.zeros((2, 2, 3))
        for row in group:
            if row["slot"] == 0:
                prior.fill(0.)
                first = b["panels"][panel][7*row["group"]]
                for role in [1, 2]:
                    np.testing.assert_array_equal(np.array(row["u"])[:, role],
                                                  np.array(first["u"])[:, 2])
            q = np.array(row["q"])[-1, 1:]
            goal = np.sum(row["prefix"], axis=0)+np.sum(row["u"], axis=0)[1:]
            expected = prior+abs((q-goal)[:, None]-np.array(row["fifth"]))
            np.testing.assert_allclose(expected, row["credit_after"], atol=1.e-10)
            prior = expected
