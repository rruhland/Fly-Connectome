import numpy as np
import pytest
from scripts.continual import motor_phase112 as app
from scripts.continual import motor_phase112_score as audit


def blank():
    return np.zeros((3,app.WIDTH))


def test_label_matures_only_after_observed_delay():
    m=app.Memory(blank())
    for i in range(4):
        m.read(.016*i,[i]*3,[i+1]*3)
        assert not m.adapt.n
    m.read(.064,[4]*3,[5]*3)
    assert m.adapt.n==1 and m.recent.n==1
    assert not m.initial.n
    m.begin()
    assert not m.pending and not m.recent.n and m.adapt.n==1
    m.read(.001,[0]*3,[1]*3)
    assert m.adapt.n==1


def test_observations_after_deadline_not_credited():
    m=app.Memory(blank())
    m.read(.01,[0]*3,[0]*3)
    m.read(.11,[2]*3,[2]*3)
    assert m.adapt.n==0 and len(m.pending)==1


def test_readout_respects_origin_and_snapshot():
    def trace(q):
        m=app.Memory(blank())
        a=[]
        for t in range(8):
            a.append(m.read(t/30.,[q+t]*3,[q+t*t]*3))
        return np.array(a)
    np.testing.assert_array_equal(trace(0.),trace(17.))
    assert trace(0.)[-1,0]>0.


def test_failed_or_duplicate_observations_do_not_update():
    m=app.Memory(blank())
    m.read(.02,[2]*3,[2]*3)
    with pytest.raises(ValueError):
        m.read(.02,[3]*3,[3]*3)
    with pytest.raises(ValueError):
        m.read(.05,[np.nan]*3,[2]*3)
    with pytest.raises(ValueError):
        m.read(.05,[2],[2]*3)
    assert m.adapt.n==0 and len(m.pending)==1


def test_all_axes_update_independently_and_trust_is_normalized():
    trust=np.full((3,3),1./3)
    after=app.update_trust(trust,np.eye(3),np.array([1.,0.,0.]))
    np.testing.assert_allclose(after.sum(axis=0),1.)
    assert after[0,0]>after[1,0] and after[1,1]<after[0,1]
    m=app.Update(blank())
    x=np.ones_like(m.w)
    for _ in range(80):
        m.learn(x,np.array([1.,0.,-1.]))
    y=m.predict(x)
    assert y[0]>.9 and y[2]<-.9 and y[1]==0.


def test_two_axis_chronologies_do_not_look_at_future_actions():
    p=dict(rotary=blank(),lags=blank(),instant=blank()[:,:app.BASE])
    q=np.arange(21).reshape(7,3)
    r=q[:-1].copy()
    def replay():
        return audit.run([(0,(np.arange(7)/30,None,q,r))],p,True)
    t=replay()
    r[3:]*=4
    u=replay()
    np.testing.assert_array_equal(t["forecast"][:4],u["forecast"][:4])
    assert not np.array_equal(t["forecast"][4],u["forecast"][4])
