import numpy as np

from scripts.experimental import tt332_rejoin_diagnostic as s


def test_signed_acceleration_displacement_for_symmetric_rest_to_rest():
    np.testing.assert_allclose(s.dynamic(0.0,0.0,1.0,-100.,100.,-2.,2.),[-.5,.5])


def test_target_rate_is_not_ignored_in_short_recovery():
    assert s.dynamic(.4,2.0,.1,-3.,3.,-2.,4.) is None
    q=s.dynamic(.4,.4,.1,-3.,3.,-2.,4.)
    assert q[0]<.04<q[1]


def test_saturated_axis_blocks_only_conflicting_reference_component():
    a=np.zeros((4,11)); b=a.copy(); maximum=np.full(5,.06)
    a[:,6]=-.06*np.arange(4); b[1,6:8]=[-.03,.02]
    p=s.projected_first(a,b,0,3,maximum)
    np.testing.assert_allclose(p['candidate_residual_rad'][:2],[.03,.02])
    np.testing.assert_allclose(p['retained_residual_rad'][:2],[0.,.02],atol=1e-12)
