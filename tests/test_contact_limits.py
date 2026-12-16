import numpy as np
from scripts.continual import free_joints as model,contact_limits_score as score


def test_saturated_axis_motion_is_reassigned_within_bounds():
    j = np.array([[1.,1.,1.]])
    x = np.array([1.4,0.,0.])
    lo,hi = -np.ones(3),np.array([1.,.1,.8])
    out = model.distribute(j,x,lo,hi)
    assert out[0]==1 and out[1]==.1 and .29<out[2]<.31
    np.testing.assert_array_equal(model.distribute(j,out,lo,hi),out)


def test_all_axes_saturated():
    np.testing.assert_array_equal(model.distribute(np.eye(2),np.array([2.,-2.]),
                                  -np.ones(2),np.ones(2)),[1.,-1.])


def test_factual_and_revised_trajectories():
    expected = model._read(model.ROOT/'results.json')
    actual = model.report()
    for d in (actual,expected):
        d.pop('cpu')
    assert expected==actual
    assert score.report()==model._read(score.ROOT/'results.json')
