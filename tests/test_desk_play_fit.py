import json
import numpy as np
from scipy.optimize import minimize
from scripts.continual import desk_play_fit as study


def test_real_replay_causality():
    histories,_=study.read()
    for t in histories[10:]:
        x=study.design(t.u)
        q=t.u.copy()
        q[3:]+=10
        np.testing.assert_array_equal(study.design(q)[:4],x[:4])
        np.testing.assert_allclose(x[:,:,0],study.base.response(t.u,study.GAIN,False))
    b=np.tile([0,4,3,-1,-3],(3,1)).T
    np.testing.assert_array_equal(study.play(b,2)[:,0],[0,2,2,1,-1])


def test_fit_on_training_only_and_prior_replay_totals():
    d=study.report()
    assert d==json.loads((study.ROOT/'results.json').read_text())
    a=d['main']['quiet']
    assert a['held']['path']==149 and a['held']['predicted']==156
    assert a['held']['error']==131 and a['held']['false']==12
    assert d['main']['play']['held']['error']==139 and not d['passed']
    assert d['main']['play']['turns']==[0,0,0]


def test_constrained_minimum():
    rng=np.random.default_rng(827)
    X=rng.normal(size=(31,4))
    for _ in range(7):
        y=rng.normal(size=31)
        f=lambda w:np.sum((y-X@w)**2)+w[1:]@w[1:]
        z=minimize(f,np.ones(4)*.25,method='SLSQP',bounds=[(0,1)]*4,
                   constraints=[dict(type='eq',fun=lambda v:v.sum()-1.)],tol=1e-9)
        assert z.success
        w=study.simplex(X,y)
        assert min(w)>=0 and abs(w.sum()-1.)<1.e-10
        np.testing.assert_allclose(f(w),f(z.x),rtol=0,atol=1.e-7)
