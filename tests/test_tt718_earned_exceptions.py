import numpy as np

from scripts.experimental import tt718_earned_exceptions as T


def test_disagreement_first_credit_later():
    x = np.zeros((3, 5))
    y = np.array([[True, False], [True, True], [False, True]])
    m = T.Memory()
    np.testing.assert_array_equal(T.stream(m, x, y, 'paired'), [1, 0, 0])
    assert len(m.rows) == 2
    assert m.choose(x[0]) == 1


def test_online_ignores_hidden_outcomes_and_preserves_initial_state():
    x = np.zeros((2, 5))
    m = T.Memory()
    m.rehearse(x[0], [True, False])
    for y in ([[False, True], [True, True]], [[False, False], [False, True]]):
        trained = T.Memory(m.rows)
        np.testing.assert_array_equal(T.stream(trained, x, np.array(y), 'online'), [0, 1])
        assert trained.choose(x[0]) == 1
    assert len(m.rows) == 1 and m.choose(x[0]) == 0
    assert m.choose(np.ones(5)) == 1


def test_positive_control_skips_losses():
    m = T.Memory()
    x = np.zeros(5)
    m.award(x, 1, False, positive_only=True)
    assert not m.rows
    m.award(x, 0, True, positive_only=True)
    assert m.choose(x) == 0
