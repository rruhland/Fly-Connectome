import numpy as np
from scripts.continual import reach, reach_score


def test_unclipped_step_preserves_net_pitch_and_hits_local_height():
    a = np.zeros((6,5))
    a[2,1:4]=[.43,.28,.14]
    u = reach.step(a)
    np.testing.assert_allclose(u.sum(),0.,atol=1e-12)
    assert u[0]==u[4]==0.
    np.testing.assert_allclose(a[2]@u,.06)
    assert np.max(abs(reach.step(a*.01)))<=.32+1.e-12
    np.testing.assert_array_equal(reach.step(a*0),0.)


def test_transformation_is_an_additive_change_in_center():
    q = np.array([-.2,-1.6,-1.4,.85,-.4])
    z = np.arange(10)*.2
    u = np.array([0.,.22,.01,-.23,0.])
    np.testing.assert_allclose(reach.center(q+u,z)-reach.center(q,z),u,atol=1.e-12)


def test_recompute_reach_comparison():
    assert reach_score.report()==reach.read(reach.ROOT/'results.json')
