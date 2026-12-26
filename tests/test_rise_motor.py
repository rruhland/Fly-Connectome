import numpy as np

from scripts.continual import rise_motor as fit


def test_sign_and_position_are_distinct_from_magnitude():
    _,x = fit.basis(1., 1.4, [.5,.5,.5], [0,1,2], [-2,2])
    np.testing.assert_array_equal(x[0,:,1],-x[1,:,1])
    np.testing.assert_array_equal(x[0,:,2],x[1,:,2])
    np.testing.assert_allclose(x[0,:,7],[0,1/14,2/14])


def test_command_adjustment_is_bounded_even_outside_practice_support():
    w = np.ones((3, fit.WIDTH))*100
    state = fit.basis(0.,1.7,[.9,.8,.7],[0,1,2],[0,3,-5])
    a = fit.policy(w,state)
    assert a.shape==(3,3) and abs(a).max()==3
    np.testing.assert_array_equal(fit.policy(0*w,state),0)


def test_ignored_first_and_expired_and_stopped_contacts():
    h = np.zeros((3,5,7))
    h[:,1:,:2] = [.1,.045]
    h[:,1:,3]=[.2,.3,.4,.5]
    h[1,1,0]=.05
    h[2,2,1]=.0449
    np.testing.assert_array_equal(fit.count(h,.4),[2,0,1])
