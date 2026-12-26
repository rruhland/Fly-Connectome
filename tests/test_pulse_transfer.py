"""CL1455. Physical time, posterior prediction and public fork checks."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import pulse_transfer as model, pulse_transfer_score as score


def test_intervening_writes_and_unknown_position_origin():
    m = model.Response()
    t = model.INTERVAL
    m.tick(0, 42, 2)
    m.tick(t / 2, 43, 6)
    m.tick(t, 46, 6)
    assert m.gram[0, 0] == pytest.approx(10)
    assert m.rhs[0] == pytest.approx(10)
    m.begin()
    m.tick(0, 12, 2, t / 2)
    m.tick(t, 13, 2)
    assert m.gram[0, 0] == pytest.approx(11)
    assert m.rhs[0] == pytest.approx(11)
    with pytest.raises(ValueError):
        m.tick(t, 13, 2)


def test_pulse_uses_physical_time():
    shape = np.array([0., 1., 0., 0., 0., 0., 0., 0.])
    t = np.arange(9) * model.INTERVAL / 2
    actual = model.pulse(shape, 1., t)
    np.testing.assert_allclose(actual, [0, 0, 30, 30, -30, -30, 0, 0], atol=1.e-10)


def test_delay_integration_by_independent_observation_space_solve():
    m = model.Response()
    x = np.arange(24).reshape(3, 8) / 10.
    y = np.array([1., 2., 1.])
    m.gram = x.T @ x
    m.rhs = x.T @ y
    means = model.shifted(model.GENERIC)
    covariance = np.eye(len(y)) + x @ x.T / model.PRECISION
    residual = y - means @ x.T
    z = np.linalg.solve(covariance, residual.T).T
    p = np.exp(-.5 * (residual * z).sum(axis=1))
    p /= p.sum()
    fit, prob = m.infer()
    np.testing.assert_allclose(prob, p)
    np.testing.assert_allclose(fit, p @ (means + z @ x / model.PRECISION))


def test_blind_to_future_and_excludes_reclipping():
    u = np.zeros((8, 5))
    z = np.arange(8) * .001
    change = [0., .3, .3, .3, 0.]
    branches = dict(edit=dict(index=1, edits=[[1, change]]),
                    clipped=dict(index=1, edits=[[1, change], [2, change]]))
    edits = score.eligible(u, branches)
    assert [k for k, _ in edits[1]] == ['edit']

    def forecast():
        return list(score.predictions(model.Response(), {'table': model.GENERIC}, u, z, edits))

    p = forecast()
    u[2:] = 8
    z[2:] = -1.
    assert p == forecast()
    np.testing.assert_allclose(p[0]['pred']['table'], p[0]['pred']['table_frozen'])


def test_pinned_replay():
    d = json.loads((score.ROOT / 'results.json').read_bytes())
    for path, token in d['pins'].items():
        assert score.digest(Path(path)) == token
    assert d['stats']['all']['edits'] == 93
    assert d['stats']['all']['offers'] == 15
    assert d['diagnostics'] == score.diagnostics(d['rows'])
    assert min(d['diagnostics']['paired_mae'].values()) >= d['diagnostics']['floor']
