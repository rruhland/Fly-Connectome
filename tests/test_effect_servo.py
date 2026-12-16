import numpy as np
from scripts.continual import effect_servo as policy,effect_servo_score as score,visible_returns


def test_shared_effect_matches_wrist_controller_at_center():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    arm = Arm()
    p = visible_returns.Player(arm,np.ones((3,5)),'steer',1.9,0.)
    p.initialize(np.zeros(5))
    incoming = np.array([.015,-.012,-1.83])
    _,rate = p.effect(p.center[:2],incoming)
    target = np.array([0.,0.,np.sqrt(19.62*visible_returns.RISE)])
    n,speed = policy.effect(incoming,target,p.factor)
    computed = policy.project(np.zeros(5),n,speed,p.jac,np.zeros(3),1)
    np.testing.assert_allclose(rate,computed,atol=1.e-12)


def test_reissue_projected_requests():
    assert score.report()==score._read(score.ROOT/'results.json')
