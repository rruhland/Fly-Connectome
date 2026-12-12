import numpy as np

from scripts.experimental import tt700_centering_reflex as M


def test_inverse_moves_opposite_to_error_and_obeys_trigger():
    delta = np.zeros((1,25,6))
    delta[0,0,0] = 1.
    inv = M.inverse(delta)[0]
    z = np.zeros(22)
    z[6] = 1.
    z[1] = z[4] = .05999
    np.testing.assert_array_equal(M.correction(z,inv),np.zeros(50))
    z[1] = z[4] = .06
    d = M.correction(z,inv)
    assert d[0]<0 and d[5]==d[0] and np.count_nonzero(d)==2
    z[1] = z[4] = .8
    assert abs(M.correction(z,inv)[0]+.38)<1.e-12


def test_tangential_error_skips_depth():
    z = np.zeros((1,22))
    z[0,1:4] = [.03,.022,-.04]
    z[0,6] = 1.
    np.testing.assert_allclose(M.tangent(z),[[.03,0.,-.04]])
