import numpy as np
from scripts.continual import motor_bridge as bridge, bridge_score, effect_spacing as study


def test_history_never_includes_current_or_future_input():
    q = np.arange(20.).reshape(4,5)
    u = q*2.
    x = bridge.history(q,u,q-2.,np.ones(5))
    assert not x[0,1:].any()
    np.testing.assert_array_equal(x[2,2:],u[1::-1])
    assert (x[1:,1]==5).all() and (x[:,0]==2).all()
    u[1:] += 9.
    np.testing.assert_array_equal(bridge.history(q,u,q-2.,np.ones(5))[:2],x[:2])


def test_reference_clipping_and_regression_end_of_episode():
    limits = np.array([[.5]*5,[-1.]*5,[1.]*5])
    u = np.array([[.6]*5,[-.6]*5])
    r = bridge.references(u,np.full(5,.9),limits)
    np.testing.assert_allclose(r[:,0],[.9,1.,.7])
    s = np.zeros((2,4,5))
    one = (0,2,r[:2],s,u)
    two = (1,2,r[1:],s,-u)
    gram = bridge.fit([one,two],limits[0])
    assert not gram[1:].any()
    np.testing.assert_allclose(gram[0,-1,-1],10*.6**2)


def test_forecast_uses_displacement_and_scales_speed():
    k = np.zeros((32,7))
    k[:,2] = .5
    query = k[0].copy()
    query[2] = .25
    result = bridge.effect(k,np.ones((32,4,5)),query)
    np.testing.assert_allclose(result[0],1.)
    np.testing.assert_allclose(result[1:],2.)


def test_short_follow_anchors_every_effect_to_initial_position():
    coef = bridge.coefficients(np.zeros((bridge.H,bridge.N+1,bridge.N+1)))
    v = np.zeros((2,4,5))
    v[:,0,:] = [[1.],[2.]]
    actor = study.Follow(np.ones(5),coef,v,[2,4])
    q = np.ones(5)*.2
    for i in range(4):
        cmd = actor(i,q,q)
        np.testing.assert_allclose(cmd,.5)
        q = q+cmd
    for n in range(1,46):
        t = study.times(n)
        assert t[-1]==n and 1<=np.diff(np.r_[0,t]).min()<=np.diff(np.r_[0,t]).max()<=4


def test_controller_bounded_and_responds_to_tracking():
    coef = np.zeros((bridge.H,bridge.N))
    coef[:,4] = 2.
    z = np.zeros(5)
    a = bridge.Actor(np.ones(5),coef,np.zeros((4,5)),1)
    np.testing.assert_allclose(a(0,z+.1,z),.2)
    np.testing.assert_allclose(a(1,z-1,z),-.8)
    assert not a(3,z+1,z).any()


def test_losses_stability_and_gate():
    rows = [dict(awards=[[1,1,1],[0,0,0]],hit=[1,1]),dict(awards=[[0,0,0],[1,1,0]],hit=[0,1])]
    r = bridge_score.stats(rows,('rolling','new'))
    assert r['new']==dict(legal=1,stable=0,saves=1,losses=1,hit=2)
    assert not bridge_score.passed(dict(full=dict(legal=60,stable=39)))
