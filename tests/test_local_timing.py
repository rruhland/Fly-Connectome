import numpy as np

from scripts.continual import local_timing as clock


def test_timing_cannot_change_age_gate_or_acceleration():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(11, 35))
    z = rng.normal(size=(11, clock.WIDTH))
    changes = rng.normal(size=(2, 11, 2, 3))
    w = rng.normal(size=(3, clock.WIDTH))
    w[0] = 0
    result = clock.rates((x, z, changes), w)
    np.testing.assert_array_equal(result[0], x)
    np.testing.assert_array_equal(result[:, :, :2], np.broadcast_to(x[:, :2], (3, 11, 2)))
    lo = np.minimum(0, changes.min(0))
    hi = np.maximum(0, changes.max(0))
    for a in [0, 1]:
        delta = result[:, :, 2+a::11]-x[:, 2+a::11]
        assert (delta >= lo[:, a]-1e-12).all()
        assert (delta <= hi[:, a]+1e-12).all()


def test_correct_and_reversed_use_the_same_effort_limits():
    w = np.arange(2*clock.WIDTH).reshape(2, -1)
    b, m, r, s, a = clock.readout(-.8, .3, w)
    np.testing.assert_array_equal(b, 0.)
    np.testing.assert_allclose(m, w[0]*.8)
    np.testing.assert_allclose(r, w[1]*.8)
    np.testing.assert_allclose(s, w[1]*.3)
    np.testing.assert_allclose(a, (m+r)/2)


def test_mixture_cannot_rewrite_the_prefix():
    x = np.ones((8, 35))
    z = np.ones((8, clock.WIDTH))
    d = np.ones((2, 8, 2, 3))
    w = np.zeros((1, clock.WIDTH))
    w[0, 0] = -.2
    u = clock.rates((x, z, d), w)
    z[5:] *= 100
    d[:, 5:] *= -1
    np.testing.assert_array_equal(clock.rates((x, z, d), w)[:, :5], u[:, :5])
