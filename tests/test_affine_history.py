import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import affine_history as model
from scripts.continual import affine_history_score as score


def test_matches_independent_weighted_ridge_with_free_intercept():
    rng = np.random.default_rng(1440)
    x = rng.normal(size=(53, 3, model.WIDTH))
    y = rng.normal(size=(53, 3))
    w = rng.random((3, 53))
    q = rng.normal(size=(3, model.WIDTH))
    expected = []
    for j in range(3):
        weights = np.sqrt(w[j]/w[j].sum())
        design = np.column_stack((x[:, j], np.ones(len(x)))) * weights[:, None]
        penalty = np.column_stack((.1*np.eye(model.WIDTH), np.zeros(model.WIDTH)))
        coef = np.linalg.lstsq(np.vstack((design, penalty)),
                               np.r_[weights*y[:, j], np.zeros(model.WIDTH)], rcond=None)[0]
        expected.append(np.r_[q[j], 1.] @ coef)
    p, level = model.affine(x, y, w, q)
    np.testing.assert_allclose(p, expected, atol=1.e-12)
    np.testing.assert_allclose(level, np.average(y, axis=0, weights=w.T))
    np.testing.assert_allclose(model.affine(x, y, w*4., q)[0], p)


def test_only_completed_transitions_carry():
    memory = model.Surface()
    z = np.zeros(3)
    u = np.array([1., -1., 2.])
    np.testing.assert_array_equal(memory.tick(0., u, z), z)
    np.testing.assert_array_equal(memory.tick(30., u, u), u)
    assert memory.n == 1
    memory.begin()
    first = memory.tick(0., -u, z, controls=True, frozen=1)
    assert memory.n == 1
    np.testing.assert_array_equal(first['local'], u)
    np.testing.assert_array_equal(first['reset'], z)
    second = memory.tick(17., z, -u, controls=True, frozen=1)
    np.testing.assert_array_equal(second['frozen'], u)
    np.testing.assert_array_equal(second['between'], u)
    np.testing.assert_array_equal(second['reset'], -u)
    np.testing.assert_array_equal(memory.y[1], -u)
    np.testing.assert_array_equal(memory.x[1, :, 0], -u)
    assert memory.n == 2


def test_clock_is_lagged_and_taps_aligned():
    m = model.Surface()
    u = np.array([1., 0., 0.])
    for i, t in enumerate((0., 30., 65., 110.)):
        m.tick(t, (i+1)*u, i*u/2)
    assert np.isnan(m.clock[0])
    np.testing.assert_allclose(m.clock[1:3], np.log([30., 32.5]))
    np.testing.assert_allclose(m.x[2, 0], [1., 1., 1., 0., 0., 0., 0., 0., .5, .5, 0., 0., 1.])
    with pytest.raises(ValueError):
        m.tick(110., u, u)
    with pytest.raises(ValueError):
        m.tick(111., u, [0., np.nan, 0.])


def test_controls_agree_on_identical_prefix_and_reset_matches_clean_run():
    a, b = model.Surface(), model.Surface()
    u = np.array([.5, .3, 1.])
    for i in range(8):
        a.tick(30.*i, u*i, -.1*u*i*i)
    a.begin()
    for i in range(6):
        x = (31.*i, u*(3-i), u*i)
        controls = a.tick(*x, controls=True)
        np.testing.assert_allclose(controls['reset'], b.tick(*x))
        if i == 0:
            np.testing.assert_allclose(controls['between'], controls['local'])


def test_replay_pins_and_decisions():
    saved = json.loads((score.ROOT/'results.json').read_text())
    for name, digest in saved['pins'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    for order in saved['orders'].values():
        for source in score.SOURCES:
            assert score.summarize([h[source] for h in order['histories']]) == order['stats'][source]
        assert score.screens(order['stats']) == order['screens']
