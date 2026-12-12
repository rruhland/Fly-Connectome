import numpy as np

from scripts.experimental import tt728_bounce_reflex as T


def test_wait_one_tick_if_still_descending():
    h = [dict(x=[0., -.6, .81, 0., -4., -1.])] * 20
    for i in [3, 4, 11, 12]:
        movement = T.shift(h, dict(constant=i), 'constant')
        assert not movement[:6].any()
        assert np.all(abs(movement[6:]) == .16)
    h[-1] = dict(x=[0., -.91, .95, 0., -4., 1.])
    assert T.when(h) == 5


def test_pulse_uses_only_readings_at_and_before_start():
    h = [dict(x=[.05, -.8, 1., .15, -4., 1.], q=[0.]*6, ref=[.1]*6)] * 20
    rng = np.random.default_rng(32)
    fit = dict(bounce=T.fit(rng.normal(size=(12, 11)), rng.normal(size=(12, 2))))
    d = T.shift(h, fit, 'bounce')
    np.testing.assert_array_equal(d, T.shift(h+[None]*5, fit, 'bounce'))
    assert not d[:5].any() and np.max(abs(d)) <= .160000001
