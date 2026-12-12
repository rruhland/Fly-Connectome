import numpy as np

from scripts.experimental import tt716_shared_reflex as T


def test_zero_reflex_and_shared_angular_correction():
    gain = np.zeros((5, 15))
    gain[:, :5] = np.eye(5)
    w = np.zeros((2, 3, 5))
    w[1, 1, 1] = .2
    y = T.emit(np.array([1., -1., 0.]), w, gain)
    np.testing.assert_array_equal(y[0], np.zeros(5))
    assert y[1, 1] == -.075
    np.testing.assert_array_equal(T.emit(np.array([1., 1., 0.]), w, gain), -y)


def test_encode_uses_signed_tangent_only():
    z = np.zeros((2, 22))
    z[:, 6] = 1.
    z[0, 1:4] = [.04, 1., -.16]
    z[1, 1:4] = [-.04, 0., .04]
    np.testing.assert_allclose(T.encode(z), [[1., .5, -1.], [1., -.5, .5]])


def test_shared_fit_costs_more_for_spoiling_a_success():
    z = np.zeros((2, 2, 3))
    z[:, :, 1] = np.eye(2)
    a, b = T.fitness(z, np.array([1., 0.]))
    assert a > b
    counts = T.summary(z, np.array([False, True]))
    assert counts['saved_first'] == [0, 1] and counts['lost'] == [0, 1]
    assert not T.eligible(counts, 1)
