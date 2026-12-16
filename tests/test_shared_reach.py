import numpy as np
from scripts.continual import shared_reach as motor,shared_reach_score as score


def test_relabeling_uses_completed_actions_and_has_no_axis_identity():
    rng = np.random.default_rng(22)
    q = rng.normal(0,.05,(6,9,5))
    r = q+rng.normal(0,.01,q.shape)
    prior = motor.fit(q,r)
    a = motor.Motor('online',prior,np.full(5,.086))
    b = motor.Motor('online',prior,np.full(5,.086))
    for t in range(6):
        x = a.step(q[0,t],r[0,t],q[0,6],6-t)
        y = b.step(q[0,t,::-1],r[0,t,::-1],q[0,6,::-1],6-t)
        np.testing.assert_allclose(x,y[::-1],atol=1e-10)
        assert a.labels==t*(t+1)//2
        assert abs(x).max()<=.8
    expected = prior[1].copy()
    for t in range(5):
        for j in range(t+1,6):
            v = q[0,t]-q[0,max(0,t-1)]
            z = motor.features(q[0,j]-q[0,t],v,r[0,t]-q[0,t],j-t)
            expected += z.T@(r[0,t+1]-r[0,t])/(5*motor.SCALE)
    np.testing.assert_allclose(a.xy,expected)


def test_public_command_reissue():
    assert score.report()==score.obs._read(score.ROOT/'results.json')
