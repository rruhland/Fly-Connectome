import numpy as np
from scripts.experimental import tt676_slant_response as T


def test_bounded_two_phase_changes_do_not_reach_last_four_controls():
    y = T.movement(np.arange(10))
    assert y.shape==(1,10,5)
    np.testing.assert_array_equal(y[0,0],y[0,2])
    np.testing.assert_array_equal(y[0,3],y[0,5])
    assert not np.any(y[0,6:])


def test_physical_sign_is_learned_and_unsupported_columns_are_zero():
    grades = np.zeros((2,2,21,6))
    grades[:,:,:,1] = 1.
    for i,v in enumerate((-T.Q.SPEED,T.Q.SPEED)):
        grades[:,i,:,3] = .3*v
        grades[:,i,1,3] += 2*T.STEP
        grades[:,i,11,3] -= 2*T.STEP
        grades[:,i,2,1] = 0.
    y = T.learn(grades)
    assert -.151<y[0]<-.13
    assert not np.any(y[1:])
