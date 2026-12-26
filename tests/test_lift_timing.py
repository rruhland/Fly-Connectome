import numpy as np
import pytest

from scripts.continual import lift_timing as timing
from scripts.continual import lift_opportunity as authority


def test_response_delay_and_missing_mass():
    np.testing.assert_allclose(timing.delay([[0, 1, 0, -2], [1, 2, 1, 0]]), [1.5, 1.5])
    with pytest.raises(ValueError):
        timing.delay([[0., -1.]])
    with pytest.raises(ValueError):
        timing.delay([[float('nan')]])


def test_late_motion_and_bounded_reserve():
    # The first axis can change by four. The third already has room.
    a = np.array([-8, -8, -8])
    v = np.array([-6, -4, -8])
    room = np.array([10, 12, 24])
    lag = np.array([1., 2., 3.])
    np.testing.assert_array_equal(timing.retain(a, v, room, 5., lag), [-2, 0, -8])
    np.testing.assert_array_equal(timing.retain(a, v, room, 1., lag), a)


def test_all_single_increment_choices_respect_braking_limits():
    position, origin, velocity = np.array([-25, 25, -24]), np.array([-6, 9, 4]), np.array([-3, 0, 1])
    legal, keep, idx = authority.choices(origin, position, velocity, np.zeros(3, int), 4)
    assert len(idx) == 17**3+1
    np.testing.assert_array_equal(idx[keep], np.arange(len(legal)))
    assert np.all(legal[idx[0]] == 0)
    # Three counts remain for axis one, zero for axis two, ten for axis three.
    bounds = [range(-3, 2), range(-4, 1), range(-3, 6)]
    assert len(legal) == 5*5*9
    for i, support in enumerate(bounds):
        np.testing.assert_array_equal(np.unique(legal[:, i]), list(support))


def test_no_loss_constraint_and_minimum_change():
    n = np.array([[1, 0, 2, 2], [0, 4, 1, 1]])
    cost = np.array([[0, 0, 2, 1], [0, 0, 1, 1]])
    assert authority.select(n, cost) == 3
    assert authority.select(n[:, :2], cost[:, :2]) == 0
