import numpy as np
import pytest

from scripts.continual import pending_travel as fit, pending_travel_score as audit


def test_unshifted_response_matches_original_ridge_from_all_prefixes():
    rng = np.random.default_rng(918)
    ref = fit.old.Model(False)
    m = fit.Response(fit.GENERIC, 1)
    for i in range(40):
        q, u = rng.normal(size=(2, 3))
        m.observe(q)
        y = m.predict([u])
        np.testing.assert_allclose(y, ref.step(q, u), atol=1.e-12)
        m.issue(u)


def test_delayed_response_changes_with_feedback_and_resets_transient():
    m = fit.Response(np.tile(np.eye(8)[0], (3, 1)))
    m.observe(np.zeros(3))
    m.issue(np.ones(3))
    m.observe(np.zeros(3))
    m.issue(np.ones(3))
    m.observe(np.ones(3))
    assert (m.posterior()[1] > .99).all()
    prev = m.posterior().copy()
    m.begin()
    np.testing.assert_array_equal(m.posterior(), prev)
    np.testing.assert_array_equal(m.predict(np.zeros((3, 3))), np.zeros(3))


def test_holds_require_same_previous_reference_and_future_commands_only_grade():
    q = np.zeros((6, 3))
    u = np.ones_like(q)
    a = fit.predict(q, u, fit.models(fit.GENERIC))
    assert [r['t'] for r in a if r['kind'] == 'pending'] == [1, 2]
    u[3] *= -1
    q[3] -= .1
    b = fit.predict(q, u, fit.models(fit.GENERIC))
    assert not any(r['kind'] == 'pending' for r in b)
    assert a[0] == b[0] and a[1] == b[1]


def test_different_prefix_rejected_and_future_observations_cannot_change_prediction():
    q, u = np.zeros((2, 2, 7, 3))
    u[1, 2:] = .1
    a = fit.effect(q, u, fit.GENERIC, 2)
    q[1, 3:] = .1
    b = fit.effect(q, u, fit.GENERIC, 2)
    assert a['observed'] != b['observed'] and a['predictions'] == b['predictions']
    q[1, 2] = .1
    with pytest.raises(AssertionError):
        fit.effect(q, u, fit.GENERIC, 2)


def test_summary_from_raw_signed_movements():
    d = audit.load(fit.ROOT/'results.json.gz', set())
    for k, name in (('real', 'real'), ('history', 'bounce')):
        assert audit.summary(d[k]) == d['stats'][name]
    for k, name in (('table', 'table_effect'), ('effects', 'bounce_effect')):
        assert audit.average([[r] for r in d[k]]) == d['stats'][name]
    assert not any(d['gates'].values())
