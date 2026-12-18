import numpy as np
from scripts.continual import impulse_pairs as fit, effect_credit as control, drift_bias


def test_inverse_relative_fits_in_any_translating_frame():
    rng = np.random.default_rng(549)
    records = []
    c = np.array([.91,.82])
    for i in range(5):
        v,n,u,b = rng.standard_normal((4,3))
        n /= np.linalg.norm(n)
        x = fit.features(v,n,u)
        np.testing.assert_allclose(fit.features(v+b,n,u+b),x)
        records.append(dict(id=1+i//3,leg=0,w=x@c+u,velocity=u,X=x))
    np.testing.assert_allclose(fit.fit(records,True),c)
    np.testing.assert_allclose(fit.fit(records,False),c)
    assert [p for _,_,p in fit.pairs(records)]==[.5,.5,1.]


def test_missing_effect_ablation_preserves_observed_offset():
    r = dict(n=np.array([0.,1.,0.]),velocity=np.zeros(3),offset=np.array([.04,.01,-.08]),
             w=np.full(3,np.nan),X=np.eye(3,2))
    e = control.effect(r,[1.,1.])
    d = np.stack((e,[0,0,0,0,0,1]))
    context = np.array([[-1.],[0.]])
    visible = control.label(d,context,'visible')
    full = control.label(d,context,'full')
    np.testing.assert_array_equal(visible[0],[.5,-1,0,0,0])
    assert np.linalg.norm(full[0,2:])>0.


def test_drift_only_updates_after_new_flight_and_caps():
    axis = np.array([0.,0.,1.])
    v = np.array([.03,0.,-2.])
    a = drift_bias.Drift(1)
    for i in range(9):
        np.testing.assert_array_equal(a.read(i,10,v,axis),0.)
    np.testing.assert_allclose(a.read(13,23,v,axis),[.01,0,0])
    np.testing.assert_allclose(a.read(15,22,v,axis),[.01,0,0])
    a.read(24,32,100*v,axis)
    assert a.n==2 and np.linalg.norm(a.bias)<=.08000001 and a.bias[2]==0.
