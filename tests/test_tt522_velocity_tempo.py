import numpy as np

from scripts.experimental.tt522_velocity_tempo import coupled_rate


def box():
    q = np.zeros(6)
    return q, np.ones(6), -np.ones(6), np.ones(6)


def test_zero_speed_correction_is_exact_same_array():
    nominal = np.linspace(-.35, .5, 6)
    issued, amount = coupled_rate(nominal, [1., 1., 1., 1., 1.], 0., *box())
    assert issued is nominal
    assert amount == 0.


def test_guard_does_not_rotate_ray_when_first_motor_saturates():
    nominal = np.array([.78, -.2, -.04, .41, .32, -.26])
    ray = np.array([1., -.5, .3, .10, 0.])
    issued, amount = coupled_rate(nominal, ray, .22, *box())
    assert np.isclose(amount, .02)
    assert np.allclose(issued[:5]-nominal[:5], amount*ray)
    assert issued[-1] == nominal[-1]
    assert np.max(np.abs(issued[:5])) <= .8 + 1.e-12


def test_released_rail_allows_braking_but_not_boost():
    ref, step, lo, hi = box()
    ref[0] = .93
    nominal = np.array([hi[0]-ref[0], .15, -.03, 0., 0., .08])
    ray = np.array([1., -.2, -.34, .33, 0.])
    assert coupled_rate(nominal, ray, .22, ref, step, lo, hi)[0] is nominal
    out, amount = coupled_rate(nominal, ray, -.22, ref, step, lo, hi)
    assert amount == -.22
    assert np.allclose(out[:5]-nominal[:5], amount*ray)
    assert np.all(ref+step*out <= hi)
    assert np.all(ref+step*out >= lo)
