import numpy as np

from scripts.experimental import tt127_clamp_continuation as t


def test_local_twist_bound_spends_only_necessary_joint_speed():
    assert abs(t.up_at_forward(np.array([1.,2.]),np.array([1.,-1.]),-np.ones(2),np.ones(2),1.)-1.)<1e-9


def test_optimistic_limit_detects_infeasible_forward_floor():
    assert t.up_at_forward(np.array([1.,2.]),np.array([1.,-1.]),-np.ones(2),np.ones(2),3.1) is None


def test_max_lift_is_unchanged_if_forward_floor_is_already_met():
    assert t.up_at_forward(np.array([1.,2.]),np.array([1.,-1.]),-np.ones(2),np.ones(2),-2.)==2.
