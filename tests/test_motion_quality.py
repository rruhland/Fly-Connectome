import numpy as np
import pytest

from scripts.continual.motion_quality import holds, score


def test_irregular_clock_and_vector():
    t = np.array([0., .01, .03, .06, .1])
    x = np.outer(t, [4., -3.5])
    s = score(t, x, ('a', 'b'))
    assert s['arm']['speed'] == pytest.approx(np.hypot(4, 3.5))
    assert s['arm']['concurrent'] == pytest.approx(1)
    assert s['arm']['jerk'] == pytest.approx(0., abs=1.e-9)
    assert s['a']['starts'] == s['b']['stops'] == 0


def test_jerk_and_inactivity():
    t = np.arange(6.)
    s = score(t, np.column_stack((t**3+5*t, np.zeros(6))), ('a', 'b'))
    assert s['a']['jerk'] == pytest.approx(6)
    assert s['b']['jerk_per_speed'] is None
    assert s['arm']['concurrent'] == 0.
    assert score(t[:2], t[:2, None]*5, ['a'])['a']['jerk'] is None


def test_hold_is_not_a_reversal():
    t = np.arange(8)*.05
    target = np.array([0, 1, 1, 1, 1, 2, 2, 3])[:, None]
    actual = np.array([0, 0, 1, 1, .5, .5, .5, .5])[:, None]
    s = score(t, actual, ['a'])['arm']
    assert (s['starts'], s['stops'], s['reversals']) == (2, 2, 1)
    h, = holds(t, target, actual, ['a'])
    assert h['reversals'] == 1
    assert h['late_deg'] == .5
    assert h['path_deg'] == 1.5
    assert h['excess_deg'] == 1.
    h, = holds(t, target, t[:, None]*10, ['a'])
    assert h['reversals'] == h['excess_deg'] == 0.


@pytest.mark.parametrize('t', [[0, 0], [1, 0], [0, float('nan')]])
def test_bad_clock(t):
    with pytest.raises(ValueError):
        score(t, [[0], [1]], ['a'])
