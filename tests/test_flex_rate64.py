"""CL2064. Rates, information timing, practice parity and archival transfer."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import flex_rate64 as m


def test_zero_is_exact_no_change_and_only_bias_changes():
    rng = np.random.default_rng(640077)
    old = rng.normal(size=m.base.DIM)
    inputs = (rng.normal(size=(9, 36)), *[rng.normal(size=(9, 3)) for _ in range(4)],
              rng.normal(size=9), rng.normal(size=9))
    baseline = m.base.modify(old, np.zeros(9), *inputs)
    zero = m.modify(np.zeros(m.DIM), old, *inputs)
    np.testing.assert_array_equal(zero, baseline)
    delta = m.modify(rng.normal(size=m.DIM), old, *inputs)-zero
    assert not np.any(np.delete(delta, [0, 12, 24], axis=1))
    assert np.any(delta[:, ::12])


def test_weighted_context_is_continuous_and_normalized():
    a = np.random.default_rng(640078).normal(size=(4, m.DIM))
    np.testing.assert_allclose(m.combine(a, np.full(4, .25)), a.mean(axis=0))
    np.testing.assert_array_equal(m.combine(a, np.eye(4)[1]), a[1])
    with pytest.raises(ValueError):
        m.combine(a, np.full(4, .3))
    with pytest.raises(ValueError):
        m.combine(a, [0., 0., -1., 2.])


def synthetic(n):
    data = []
    for k in range(n):
        t = k/30.
        frame = SimpleNamespace(face=[310., 350.+np.sin(k)], stamp=t-.010, processed=t-.008)
        obs = SimpleNamespace(time=t, q=[0., np.sin(k)*.04, 0., 0., 0.],
                              blade=[310., 350., 80.], frames=[frame])
        data.append((obs, SimpleNamespace(enabled=4 <= k < 16), None))
    return data


def test_future_tail_does_not_affect_calibration():
    log = synthetic(22)
    expected = m.optical_cost(log[:16])
    assert expected is not None
    log[18][0].frames[0].processed = 999.
    np.testing.assert_array_equal(expected, m.optical_cost(log))
    assert m.optical_cost(log[:4]) is None
    log[8][0].frames[0].processed = 999.
    with pytest.raises(ValueError):
        m.optical_cost(log)


def test_history_gates_and_wrong_context():
    from scripts.continual import flex_rate64_trial as trial
    learned = np.arange(4*m.DIM).reshape(4, -1)
    pooled = np.full(m.DIM, 123.)
    history = m.optical.Evidence()
    for role in trial.ROLES:
        assert not trial.readout(role, learned, pooled, history)[0].any()
    cost = np.full_like(history.total, 5000.)
    cost[1] = 0.
    history.add(cost)
    for role in ("warm", "auto", "first"):
        np.testing.assert_array_equal(trial.readout(role, learned, pooled, history)[0], learned[1])
    np.testing.assert_array_equal(trial.readout("wrong", learned, pooled, history)[0], learned[3])
    np.testing.assert_array_equal(trial.readout("uniform", learned, pooled, history)[0], learned.mean(0))
    np.testing.assert_array_equal(trial.readout("general", learned, pooled, history)[0], pooled)


def test_paired_same_launch_and_timing_held_transfer():
    from scripts.continual import flex_rate64_bank as bank
    for i in range(4):
        x, k, a, b = bank.room("test", i, 0.)
        y, l, c, d = bank.room("test", i, .25)
        assert (a, b) == (c, d) and a != b
        np.testing.assert_array_equal(k, l)
        np.testing.assert_array_equal(np.delete(x, np.s_[128:138], axis=1),
                                      np.delete(y, np.s_[128:138], axis=1))
        assert np.any(x[:, 128:138] != y[:, 128:138])


def test_equal_budget_and_paired_practice_inputs():
    from scripts.continual import flex_rate64_fit as fit
    specialist, general = fit.models()
    assert specialist.shape == (4, m.DIM) and general.shape == (m.DIM,)
    data = fit.bank.read("practice")
    for group in fit.paired(data):
        assert not np.any(data.dropped[group]) and not np.any(data.dropped[group+8])
        for k in ("scale", "delay", "noise", "lateral", "seed", "kernels"):
            a = getattr(data, k)
            np.testing.assert_array_equal(a[group], a[group+8])
    with np.load(fit.ROOT/"conditional.npz") as p:
        assert p["indices"].shape == (fit.STEPS, fit.SHOTS)
        np.testing.assert_array_equal(p["indices"][:, 16:], p["indices"][:, :16]+8)


def test_trial_does_not_consume_current_outcomes():
    from scripts.continual import flex_rate64_report as report
    summary = report.summary()
    assert summary == json.loads(report.OUT.read_bytes())
    for z in summary["panels"].values():
        assert z["phases"]["all"]["warm"]["n"] == 192
        initial = [a["combined"] for a in z["phases"]["initial"].values()]
        assert all(v == initial[0] for v in initial)
        assert z["evidence"]["warm"]["accepted"] <= 192
