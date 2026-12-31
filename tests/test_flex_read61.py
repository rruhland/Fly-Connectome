"""CL2061. Public-only time ordering, held movement, and paired denominators."""
import json

import numpy as np
import pytest

from scripts.continual import flex_read61 as f


def test_rigid_basis_and_quiet_prefix():
    s = f.speeds(np.array([20., 30., 50.]))
    n = len(f.KNOTS)
    np.testing.assert_allclose(s[-1, :n], 30., atol=1.e-8)
    np.testing.assert_allclose(s[-1, n:], 50., atol=1.e-8)
    assert np.abs(f.speeds(np.zeros(8))).max() == 0.
    np.testing.assert_allclose(s, f.speeds(np.array([0., 0., 20., 30., 50.])), atol=1.e-8)


def test_held_step_velocity_agrees_with_independent_replay():
    from scripts.continual import receipt_court as m
    rng = np.random.default_rng(206100)
    kernel = rng.normal(size=(3, 3, 11))
    kernel[:, :, -1] = 1.
    u = rng.integers(-10, 10, size=(24, 3))
    u[:, 0] = np.arange(len(u))
    for n in (1, 4, 10, 11, 12, 24):
        body = m.Actuator(kernel)
        q = np.vstack((np.zeros((1, 3)), *[body.issue(x[None]) for x in [*u[:n], u[n-1]]]))
        np.testing.assert_allclose(f.future(u[:n], kernel), np.diff(q[-3:], axis=0), atol=1.e-10)


def test_forecast_agrees_with_held_future_prior_and_current_history():
    kernel = np.broadcast_to(np.linspace(.5, 1., 11), (3, 3, 11))
    q = np.array([[0., 0., 0.], [3., 0., 1.]])
    u = np.array([[6., 0., 2.], [7., 0., 3.]])
    predicted = f.forecast(q, u, kernel)
    v = np.array([[3., 0., 1.], [.8, 0., .6], [.35, 0., .15]]) @ f.VERTICAL * 30
    np.testing.assert_allclose(predicted, f.speeds(v), atol=1.e-9)
    with pytest.raises(ValueError):
        f.forecast(q, u[:1], kernel)


def synthetic():
    t = np.arange(36)/30.
    q = np.sin(t*14.)[:, None]*np.full(3, 20.)
    stamps = t[3:]-.002
    dv = np.diff(np.diff(q @ f.VERTICAL)*30., prepend=0.)
    y = np.mean([f.response(stamps[:, None]-.045+dt-t[:-1])[2] @ dv
                 for dt in f.SHUTTER], axis=0)
    return q, np.column_stack([stamps, 350.-y])


def test_joint_shutter_and_tool_identification():
    q, m = synthetic()
    a = f.Evidence()
    np.testing.assert_array_equal(a.weights(), [.25]*4)
    assert a.delays() is None
    a.add(f.errors(q, m, 76.))
    assert a.samples == 1
    assert a.delays()[1] == 45 and np.argmax(a.weights()) == 2
    assert np.argmax(a.weights(45)) == 2
    with pytest.raises(ValueError):
        a.weights(43)


def test_only_observed_completed_optical_history():
    q, m = synthetic()
    assert f.errors(q, m[:7], 76.) is None
    assert f.errors(q*0., m, 76.) is None
    with pytest.raises(ValueError):
        f.errors(q[:-1], m, 76.)
    with pytest.raises(ValueError):
        f.errors(q, m[::-1], 76.)
    with pytest.raises(ValueError):
        f.errors(q, m, 0.)
    with pytest.raises(ValueError):
        f.errors(q*np.nan, m, 76.)


def test_shift_invariance_and_no_information_fallback():
    q, m = synthetic()
    np.testing.assert_allclose(f.errors(q, m, 76.), f.errors(q, m+[0., 1.], 76.), atol=1.e-9)
    a = f.Evidence()
    a.add(f.errors(q, [], 76.))
    assert a.samples == 0 and a.delays() is None
    np.testing.assert_array_equal(a.weights(), [.25]*4)


def test_same_frozen_forecast_on_matched_interventions():
    from scripts.continual.flex_read61_study import DATA, SCORES, delivery
    records = delivery.read(DATA)["records"]
    for name, panel in records.items():
        assert len(panel) == 64
        prior = [0]*8
        for r in panel:
            if not r["active"]:
                continue
            assert r["prior"] == prior[r["i"]]
            prior[r["i"]] += int(r["accepted"])
            if r["prior"] == 0:
                np.testing.assert_array_equal(r["weights"][0], r["weights"][2])
    for name in ("swapped", "near", "far", "age"):
        for a, b in zip(records["teacher"], records[name], strict=True):
            assert (a["i"], a["j"], a["active"]) == (b["i"], b["j"], b["active"])
            if not a["active"]:
                continue
            for p, q in zip(a["far"], b["matched"], strict=True):
                if p is None:
                    assert q is None
                    continue
                assert p[:2] == q[:2]
                assert p[4+SCORES.index("frozen")] == q[4+SCORES.index("frozen")]
                if name == "age":
                    assert p[3] == q[3]


def test_paired_counts_and_attribution_reproduce():
    from scripts.continual import flex_read61_losses as post, flex_read61_report as summary
    actual = summary.report()
    assert actual == json.loads(summary.OUT.read_bytes())
    assert actual["panels"]["mjpg-same"]["primary"]["n"] == 52
    assert actual["paired"]["swapped"]["triples"]["n"] == 33
    losses = post.attribution()
    assert losses == json.loads(post.FILE.read_bytes())
    assert sum(losses["first"].values()) == losses["n"] == 11
