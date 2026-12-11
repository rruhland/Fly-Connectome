import numpy as np

from scripts.experimental.tt603_finish import Finish, Handoff


def test_training_prefix_is_finite_and_no_correction_leaves_base_intact():
    prefix = [[.4]*6]*10
    fn = Handoff(prefix, None)
    base = np.array([.3]*6)
    for cmd in prefix:
        np.testing.assert_array_equal(fn(None, base, None), cmd)
    assert fn(None, base, None) is base


def test_tied_success_contrast_and_joint_limits():
    age = np.full(3, 10)
    bank = (age, np.zeros((3,26)), np.ones((3,5)), np.ones(3,dtype=bool))
    q = np.zeros(6)
    x = np.array([0.,-1.,.96,0.,-3.5,0.])
    args = (10, x, q, q, np.ones(6), -np.ones(6), np.full(6,.5), q, q)
    np.testing.assert_array_equal(Finish(bank, True).command(*args), q)
    np.testing.assert_array_equal(Finish(bank, False).command(*args), [.5]*5+[0.])
