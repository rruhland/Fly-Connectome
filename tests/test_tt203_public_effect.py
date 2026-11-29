import numpy as np

from scripts.experimental import tt203_public_effect as p
from scripts.experimental.tt203_effect_learning import Larger
from scripts.experimental.tt199_joint_feedback import History,SHAPE


def test_paid_motion_direction_is_not_contact_or_proximity_credit():
    incoming=np.array([.35,-3.4,-.2]);desired=np.array([.1,3.2,2.5])
    assert p.progress(incoming,incoming,desired)==0.
    assert abs(p.progress(incoming,desired,desired)-1.)<1.e-10
    assert p.progress(incoming,np.array([.4,-2.8,-2.3]),desired)<0.
    assert p.progress(incoming,np.array([4.1,3.2,2.5]),desired)<.9
    assert p.by_pv(None,[]) is None


def test_stronger_unprotected_feedback_keeps_robust_residual_same():
    w=np.full(SHAPE,.1);f=np.full(SHAPE,.5);u=np.zeros(5);a,b=History([0]*6),Larger([0]*6)
    assert np.array_equal(a.choose(np.zeros(SHAPE),f,1.,u,False),u)
    assert np.linalg.norm(b.choose(w,f,1.,u,False))>np.linalg.norm(a.choose(w,f,1.,u,False))
    a,b=History([0]*6),Larger([0]*6)
    assert np.allclose(a.choose(w,f,1.,u,True),b.choose(w,f,1.,u,True),rtol=0.,atol=1.e-16)
