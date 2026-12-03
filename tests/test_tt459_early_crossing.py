import numpy as np
from scripts.experimental.tt459_early_crossing import Crossing, FIRST, early, ray


def test_inward_ray_matters_instead_of_current_lateral_sign():
    x = np.array([-.40,.78,1.16,1.58,-5.15,-.25])
    assert x[0] < 0 < ray(x)
    assert early(x)
    assert not early(np.array([.40,.78,1.16,-1.58,-5.15,-.25]))


def test_two_causal_observations_then_current_measured_joint_feedback():
    actor = Crossing(FIRST[0])
    q = np.array([-.02,-1.74,-1.69,1.59,-.72,0.])
    ref = q.copy()
    u = np.zeros(6)
    stride = np.full(6,.04)
    lo, hi = np.full(6,-2.),np.full(6,2.)
    x1 = np.array([-.42,.88,1.16,1.58,-5.15,-.25])
    x2 = np.array([-.39,.80,1.15,1.57,-5.12,-.25])
    assert np.array_equal(actor.command(11,x1,q,ref,stride,lo,hi,u),u)
    outward = np.array([-.55,1.22,1.10,-.73,2.88,.72])
    assert np.array_equal(actor.command(12,outward,q,ref,stride,lo,hi,u),u)
    assert np.array_equal(actor.command(13,x1,q,ref,stride,lo,hi,u),u)
    action = actor.command(14,x2,q,ref,stride,lo,hi,u)
    assert action[0] < 0. and np.max(np.abs(action)) <= .8 and action[5] == 0.
    # The same ball at the same causal state produces a different command if
    # the measured follower is already moving to the requested configuration.
    q[0] = -1.0
    ref[0] = -1.0
    caught_up = actor.command(15,x2,q,ref,stride,lo,hi,u)
    assert caught_up[0] > action[0]
    assert np.array_equal(actor.command(16,outward,q,ref,stride,lo,hi,u),u)
