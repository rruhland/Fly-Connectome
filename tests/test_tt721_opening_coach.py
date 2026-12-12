import numpy as np

from scripts.experimental import tt721_opening_coach as T


def test_teaching_choice_uses_nominal_legality_before_cost():
    v = np.zeros((3, 16, 3))
    v[0, 1, 0] = -10.
    v[0, 3, :2] = [20., 1.]
    v[1, 2, :2] = [10., 1.]
    v[1, 4, :2] = [2., 1.]
    v[2, 5, 0] = -2.
    row = dict(late=v[0], early_and_both=v[1:].transpose(1, 0, 2))
    assert T.choices(row) == ([3, 4, 5], 1)
