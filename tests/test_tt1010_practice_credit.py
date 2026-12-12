import numpy as np
from scripts.experimental import tt1010_practice_credit as T


def test_trial_hides_unattempted_outcomes():
    p = T.Practice([], 5, 'carry')
    calls = []

    def award(j):
        calls.append(j)
        assert len(calls) <= 2
        return len(calls) == 2

    r = p.trial(np.zeros(2), award, 4)
    assert r == dict(actions=[0, 1], solved=True, cost=2)
    np.testing.assert_array_equal(p.rows[0][-1], [0, 1, -1, -1, -1])


def test_exact_random():
    trial = (0, None, False, np.array([1, 0, 0]))
    s = T.random_score([trial], 2)
    np.testing.assert_allclose([s['first'], s['solved'], s['cost']], [1/3, 2/3, 2])


def test_ablations():
    for mode, expected in [('frozen', None), ('rewards', [-1, 1, -1]), ('errors', [0, -1, -1])]:
        p = T.Practice([], 3, mode)
        p.trial(np.ones(1), bool, 2)
        if expected is None:
            assert not p.rows
        else:
            np.testing.assert_array_equal(p.rows[0][-1], expected)
