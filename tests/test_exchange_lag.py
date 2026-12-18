import numpy as np
import pytest
from scripts.continual import exchange_lag as lag, edge_teacher as fit
from scripts.continual import first_position as first, ray_seed as seed, visible_returns


def test_response_learns_cross_joint_without_viewing_the_future():
    model = lag.Response(np.zeros((5,6)))
    x = np.array([4.,0.,0.,0.,0.])
    np.testing.assert_array_equal(model.issue(x),np.zeros(5))
    with pytest.raises(ValueError):
        model.issue(x)
    model.observe(-x*.5)
    with pytest.raises(ValueError):
        model.observe(x)
    _,_,delta = model.predict(np.full(5,4.))
    assert delta[0]<delta[1]<0
    np.testing.assert_array_equal(delta[1:],np.full(4,delta[1]))


def test_response_uses_only_the_actual_three_last_writes():
    table = np.tile([1.,2.,3.,4.,5.,6.],(5,1))
    model = lag.Response(table)
    for step,y in zip((2.,1.,4.,2.),(2.,7.,17.,19.)):
        v = np.full(5,step)
        assert np.all(model.issue(v)==y)
        model.observe(np.full(5,y))


def test_selection_is_invariant_to_the_sign_of_the_paddle_axis():
    xyz = np.array([[.09,.023,0.],[0.,.026,0.]])
    n = np.array([[0.,1.,0.],[0.,1.,0.]])
    args = (n*-3.,np.ones_like(n),n,n)
    a,b = [fit.residual(xyz,d,*args,False) for d in (n,-n)]
    np.testing.assert_allclose(a,b)
    flat = fit.residual(xyz,n,*args,True)
    np.testing.assert_allclose(a[1],flat[1])
    assert not np.allclose(a[0],flat[0])


def test_motion_limits_and_unchanged_center():
    tape = np.ones((46,5))*.3
    x = np.vstack([np.zeros(10),np.ones(10)*3,-np.ones(10)*3])
    u = fit.movements(tape,20.,np.ones(5)*.03,x)
    np.testing.assert_array_equal(u[0],tape)
    assert u.min()==-.8 and u.max()==.8


def test_initial_position_is_used_once_and_only_with_a_known_interval():
    p = first.FirstPosition(visible_returns.Flight(),0,2)
    y = np.array([0.,0.,1.3,.1,0.,-.3])
    assert p.update(2,y,1.) is None
    np.testing.assert_allclose(p.flight.recent[0][1],y[:3]-y[3:]/30)
    assert p.update(4,y,1.) is not None
    later = first.FirstPosition(visible_returns.Flight(),0,2)
    assert later.update(4,y,1.) is None
    assert later.update(6,y,1.) is None
    with pytest.raises(ValueError):
        first.FirstPosition(visible_returns.Flight(),0,1)


def test_bearing_fit_ignores_first_range_and_reverts_to_regular_estimation():
    eye = np.array([-.4,-1.3,1.8])
    pos = np.array([0.,-1.,1.3])
    p,q = [pos+[t*.03,-t*.02,-4.905*t*t] for t in (1/30,2/30)]
    np.testing.assert_allclose(seed.seed(eye,eye+1.4*(pos-eye),p,q,1/30),pos,atol=1e-10)
    f = seed.Initial(visible_returns.Flight(),eye)
    y = np.r_[p,(p-pos)*30]
    z = np.r_[q,(q-p)*30]
    assert f.update(2,y,1.) is None
    assert f.update(4,z,1.) is not None
    assert [t for t,_ in f.flight.recent]==[2,4]
    old = visible_returns.Flight()
    old.update(2,y,1.)
    old.update(4,z,1.)
    for a,b in zip(f.update(6,z,1.),old.update(6,z,1.)):
        np.testing.assert_array_equal(a,b)


def test_passive_probe_does_not_act_on_first_upward_observation_or_release():
    from scripts.continual import passive_start
    samples = []
    probe = passive_start.Mask(lambda x,q:samples.append((x,q)))
    packets = [np.r_[np.zeros(5),z] for z in (.8,-.2,.7,-1.,.1,.8,-1.)]
    for j,x in enumerate(packets):
        probe.step(x,j)
    assert probe.seen==5 and all(x is None for x,q in samples[:5])
    for j,(x,q) in enumerate(samples):
        assert q==j
        if j>=5:
            np.testing.assert_array_equal(x,packets[j])
