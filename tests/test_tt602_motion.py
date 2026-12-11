import numpy as np

from scripts.experimental.tt602_motion import extract, crossfit


class Board:
    def predict(self, q):
        return np.tile([0., -1.5, 1., 0., -1., 0.], (len(q), 1))


def sample(t, y, speed):
    return dict(t=t, q=[0.]*6, ref=[0.]*6, x=[0., y, 1., 0., speed, 0.])


def test_first_crossing_and_missing_exit_are_independent():
    approach = [sample(0, -1.1, -3.), sample(1, -1.3, -3.), sample(2, -1.31, -3.)]
    x, v = extract(approach, [0.]*6, Board())
    assert v is None and x[.24][0] == 1 and .14 not in x
    y, w = extract(approach + [sample(3, -1.2, 3.), sample(4, -1.1, 4.)], [0.]*6, Board())
    np.testing.assert_allclose(w, [0., 3.5, 0.])
    for gap in x:
        for before, after in zip(x[gap], y[gap], strict=True):
            np.testing.assert_array_equal(before, after)


def test_holding_out_a_parent_excludes_all_its_alternatives():
    x = np.arange(12).reshape(6, 2)
    group = np.array([1, 1, 2, 2, 3, 3])
    y = np.arange(6.)
    first = crossfit(x, y, group)
    y[group == 2] += 500
    np.testing.assert_array_equal(first[group == 2], crossfit(x, y, group)[group == 2])
