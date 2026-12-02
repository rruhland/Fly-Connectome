import numpy as np

from scripts.experimental import tt413_optical_transport as o, tt413_skill_transport as t


def test_learner_never_rotates_the_ball_velocity_or_changes_its_height():
    x=np.array([.35,-1.5,1.03,.2,-4.9,.12])
    q=t.shifted(x,np.array([.23,.08,0.]))
    np.testing.assert_allclose(q[:3],[.12,-1.58,1.03])
    np.testing.assert_array_equal(q[3:],x[3:])


def test_measured_yaw_at_zero_is_identity_and_uses_only_encoders():
    m=o.YawMap();q=m.home.copy();b=q.copy();b[0]+=.58
    a=m.predict(q)[0];z=m.predict(b)[0]
    np.testing.assert_allclose(z[:3],o.rotate(a[:3]-m.pivot,m.slope*.58)+m.pivot,atol=1e-11)
    np.testing.assert_allclose(z[3:],o.rotate(a[3:],m.slope*.58),atol=1e-11)


def test_no_reward_advantage_preserves_the_original_behavior():
    key=np.ones((5,5))
    model=dict(x=key,reward=np.zeros((5,3)),doses=np.ones(5))
    assert t.decision(model,key[0])=='zero'
    model['reward'][:,2]=1.
    assert t.decision(model,key[0])=='face'
    assert t.decision(model,key[0]+20.)=='zero'
