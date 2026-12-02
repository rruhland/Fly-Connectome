import numpy as np
from scripts.experimental import tt395_relative_policy as e
from scripts.experimental import tt395_optical_board as o


def test_polynomial_uses_no_ball_or_world_information():
    x = np.array([[1.,2.],[0.,3.]])
    np.testing.assert_array_equal(o.polynomial(x,3), [[1,1,2,1,2,4,1,2,4,8],
                                                         [1,0,3,0,0,9,0,0,0,27]])


def test_optical_relative_state_is_invariant_to_common_translation_and_velocity():
    pose = np.array([[.20,-1.42,1.05,.02,.9998,0.]])
    old = pose.copy()
    x = np.array([[-.21,-1.12,1.22,-.20,-2.4,.36]])
    q = np.zeros((1,6))
    ordinary,_ = e.code(x,q,q,q,q,old,pose)
    motion = np.array([.01,.08,.002])
    translation = np.array([.12,-.032,.091])
    pose2=pose.copy();pose2[:,:3]+=translation
    old2=old.copy();old2[:,:3]+=translation-motion
    x2=x.copy();x2[:,:3]+=translation;x2[:,3:]+=motion/(2*e.DT)
    altered,_=e.code(x2,q,q,q,q,old2,pose2)
    # The local ball offset and velocity remain the same when ball and board
    # are carried together. Joint/ref/normal features are unchanged too.
    np.testing.assert_allclose(ordinary,altered,atol=2e-15)


def test_inverse_preserves_zero_gate_and_exact_joint_anchor():
    j=np.zeros((2,5,6));j[0,:,:5]=np.eye(5);j[1]=j[0]
    y=np.zeros((2,17));y[:,:5]=.25;y[:,12:]=.25
    base=np.zeros((2,5))
    np.testing.assert_allclose(e.motor(j,np.array([.0,1.]),y,base,True),[[0.]*5,[.25]*5])
