"""Check the fixed-time vertical model with a separate scalar flight calculation."""
import json

import numpy as np
import pytest

from scripts.continual import finite_lift as study


def example():
    return json.loads(study.cycle.PREFIX.read_bytes())['rows'][0]


def test_read_position_and_one_sided_rate():
    z = np.array([[0.], [2.], [7.]])
    data = (np.arange(1., 4.), z, np.array([[0.], [2.], [5.]]))
    assert study.sample(data, 1.5) == (1., 2.)
    assert study.sample(data, 2.) == (2., 2.)
    assert study.sample(data, 2.5) == (4.5, 5.)
    with pytest.raises(ValueError):
        study.sample(data, 3.05)


def test_passive_gravity_and_restitution():
    p = np.zeros(138)
    p[109], p[117] = .62, .5*study.G
    data = (np.arange(4.), np.zeros((4, 1)), np.zeros((4, 1)))
    residual, approach, lift, launch = study.flights(data, p, [1., 2.24])
    np.testing.assert_allclose(residual, 0., atol=1.e-12)
    np.testing.assert_allclose(lift, 0.)
    np.testing.assert_allclose(approach[:, 0], study.G*np.array([1., .62]))
    np.testing.assert_allclose(launch, .62*approach)


def test_finite_model_solutions():
    r = example()
    p = np.array(r['params'])
    with study.replay.recorder(study.SOURCE) as read:
        data = study.response(read, r)
    times = (p[120]+np.sqrt(p[120]**2+2*study.G*(p[117]-p[127]-.026)))/study.G + np.array([0., 8.5, 14.])/30
    s = study.solve(study.bounds(r), data, p, times)
    assert s['height'] >= .045
    x = np.r_[np.ravel(s['pitch']), 1.]
    z, w, last = p[117], p[120], 0.
    for j, t in enumerate(times):
        dt = t-last
        v = w-study.G*dt
        z += .5*(w+v)*dt
        h, u = study.sample(data, t)
        assert z == pytest.approx(h@x, abs=1.e-7)
        w = u@x+p[109]*(u@x-v)
        assert w == pytest.approx(s['launch'][j])
        last = t
    assert min(s['launch'][1:])**2/(2*study.G) == pytest.approx(s['height'])


def test_quantized_motion_brakes_into_expiry():
    r = example()
    target = np.random.default_rng(1).uniform(-34, 34, (r['stop']-r['start'], 3))
    a = study.quantize(r, target)
    assert abs(a).max() <= 34
    np.testing.assert_equal(a[r['stop']:], np.broadcast_to(a[r['stop']-1], a[r['stop']:].shape))
    assert abs(np.diff(a[:, 1:4], axis=0, n=2)).max() <= 7
    assert abs(np.diff(a[r['k']-2:, 1:4], axis=0, n=2)).max() <= 4
