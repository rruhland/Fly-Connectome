import numpy as np
from scripts.experimental import tt715_speed_skill as P


def test_acquired_motor_change_is_bounded_and_sign_preserving():
    x = np.linspace(-4., 5., 50)
    y = P.solve(np.eye(50), x)
    np.testing.assert_allclose(y, .28*x/5.)
    np.testing.assert_array_equal(P.solve(np.eye(50), np.zeros(50)), np.zeros(50))


def test_no_contact_has_no_separation_credit():
    fb = np.zeros((6, 3, 9))
    fb[:, 1, 3] = .2
    ok = np.zeros((6, 3), bool)
    ok[:, 1] = True
    assert not P.stats(ok, fb)['pass_pulse']
    fb[:, :, 1] = 1.
    assert P.stats(ok, fb)['pass_pulse']
    fb[0, 2, 1] = 0.
    assert not P.stats(ok, fb)['pass_pulse']


def test_only_forward_departure_and_preservation_terms_in_target():
    z = np.zeros((1, 22))
    z[0, 6] = 1.
    z[0, 19] = .6
    y = P.effect(z)
    assert y.shape == (1, 8) and y[0, -1] == 1.
    z[0, 18] = 2.
    z[0, 20] = -100.
    np.testing.assert_array_equal(y, P.effect(z))
