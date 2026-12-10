from unittest.mock import patch

import numpy as np

from scripts.experimental import tt579_effect_servo as servo


def sample(t, y, vy, up=0.):
    return {'t': t, 'x': [0., y, .9, 0., vy, up]}


def test_first_public_outgoing_readout_is_not_later_receipt_or_native_timing():
    w = [sample(3, -1.0, -4.), sample(4, -1.3, 3., 1.),
         sample(5, -1.25, 3.2, 1.4), sample(6, -.47, 3.4, .4),
         sample(8, -.7, -2.), sample(9, -1.3, 6., 5.),
         sample(10, -1.2, 6., 5.)]
    np.testing.assert_allclose(servo.optic(w), [0., 3.1, 1.2])
    assert servo.optic(w[:2]) is None
    assert servo.optic(w[1:3]) is None


def test_continuous_gain_scales_feasible_rate_not_normalized_intent():
    x = np.array([0., -.55, .88, 0., -4., 0.])
    q = np.zeros(6)
    u = np.array([.76, -.27, .10, .29, .42, 0.])
    stride = np.full(6, .08666)
    lo = np.full(6, -.3)
    hi = np.full(6, +.3)
    proj = np.eye(5)
    d = np.array([.3, -.2, .3, .16, 0.])
    with patch.object(servo, 'direction', return_value=(d, .9, None)):
        pure = servo.current_law(x,q,q,stride,lo,hi,u,proj,1,1.)
        tiny = servo.current_law(x,q,q,stride,lo,hi,u,proj,1,.3)
        stock = servo.current_law(x,q,q,stride,lo,hi,u,proj,1,0.)
        np.testing.assert_array_equal(stock,u)
        np.testing.assert_allclose(tiny-u,.3*(pure-u))
        assert pure[0] == .8
        assert tiny[0] < pure[0]


def test_counterexample_credit_keeps_legal_wins_and_does_not_price_unoffered_ball():
    win = dict(legal=True, powered=False, won=True, next_legal=None)
    fault = dict(legal=False, powered=False, won=False, next_legal=None)
    next_paid = dict(legal=True,powered=True,won=False,next_legal=True)
    next_failure = dict(legal=True,powered=True,won=False,next_legal=False)
    assert servo.credit(fault,win) == 1.
    assert servo.credit(win,next_paid) == 0.
    assert servo.credit(next_failure,next_paid) == .4


def test_matched_delta_action_basis_anchors_exact_no_change():
    v = np.array([[0., 0., 0., 0., 0.], [1., -.3, .4, .1, 0.]])
    out = servo.action_features(v)
    np.testing.assert_array_equal(out[0], np.zeros(10))
    np.testing.assert_array_equal(out[1,:5],v[1])
    np.testing.assert_array_equal(out[1,5:],v[1]**2)
