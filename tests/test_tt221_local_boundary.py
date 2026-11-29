import numpy as np

from scripts.experimental.tt221_local_boundary import Bandit, region


def test_regions_only_use_visible_motion():
    left = np.array([-.03, -.68, .92, -.55, -3.3, 1.])
    assert region(left) == 0
    left[[0, 3]] *= -1
    assert region(left) == 1
    left[4] = 3.
    assert region(left) is None


def test_balanced_online_exploration_with_no_cross_context_update():
    m = Bandit(True)
    first = [m.assign(0, 'practice') for i in range(4)]
    assert set(first) == {(0, True), (1, True), (2, True), (3, True)}
    assert m.assign(0, 'practice') == (None, False)
    for reward in (1.4, .0):
        m.update(dict(cell=0, option=0, explore=True), reward, .5, 10)
    assert m.assign(0, 'held') == (0, False)
    assert m.assign(1, 'held') == (None, False)
    assert m.count == [5, 0]
    assert set(m.assign(1, 'practice') for _ in range(4)) == set(first)


def test_unobserved_optical_echo_is_not_an_adverse_measurement_or_certified_action():
    a, b = Bandit(True), Bandit(False)
    d = dict(cell=0, option=3, explore=True)
    for m in (a, b):
        m.update(d, 1.4, .85, 0)
        m.update(d, .0, None, 8)
        assert m.best(0) is None  # Stock scored only on the unissued action.
    assert a.current(0) == b.current(0)
    a.update(d, .0, 0., 8)
    b.update(d, .0, 0., 8)
    assert a.current(0)[3] < b.current(0)[3]
