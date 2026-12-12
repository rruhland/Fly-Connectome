import numpy as np

from scripts.experimental import tt726_safe_mixture as T


def test_equal_weights_cancel_and_regression_costs_two():
    m = T.Mixture()
    np.testing.assert_array_equal(m.adjustment(), np.zeros((10, 5)))
    wins = np.zeros(17)
    wins[2] = 1.
    m.learn(wins)
    assert m.credit[2] == 1.
    m.learn(1.-wins)
    assert m.credit[2] == -1.
    assert np.max(abs(m.adjustment())) < .16


def test_own_label_never_changes_current_action():
    a = np.ones((96, 17))
    b = a.copy()
    b[48, 1] = 0
    wa, wb = T.course(a)[0], T.course(b)[0]
    np.testing.assert_array_equal(wa[:49], wb[:49])
    assert not np.array_equal(wa[49, 1], wb[49, 1])
    np.testing.assert_array_equal(wa[:, 4], wb[:, 4])
