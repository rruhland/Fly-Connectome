import json
import numpy as np
from scripts.continual import native_residual_priors as model


def test_past_motion_and_issued_changes():
    m=model
    a,b,drops,_=m.stream.inputs()
    g=a[0]['points'][0]
    v=m.point(g)
    q=np.rad2deg(np.array([r[2][1:4] for r in g['obs']]))
    ref=np.rad2deg(np.array([r[3][1:4] for r in g['obs']]))
    np.testing.assert_allclose(v.design[:,:,:1]*v.scale,np.diff(ref,axis=0)[:,:,None],atol=1.e-12)
    np.testing.assert_allclose(v.design[1:,:,6]*v.scale,np.diff(q,axis=0)[:-1],atol=1.e-12)
    np.testing.assert_allclose(v.design[:,:,5]*v.scale,(ref-q)[:-1],atol=1.e-12)
    raw=drops[1][2][-1]
    z=m.desk(raw)
    np.testing.assert_allclose((z.response+z.design[:,:,6])*z.scale,raw.y,atol=1.e-12)
    np.testing.assert_allclose(z.design[1:,:,5]*z.scale,(raw.x[:,:,0]-raw.y).cumsum(0)[:-1])


def test_explicit_batch_likelihood_and_causality():
    rng=np.random.default_rng(823)
    def run():
        return model.signals(*(rng.normal(0,.07,(29,3)) for _ in range(3)),.7)
    priors=[model.prior(run()),model.prior(run())]
    sample=run()
    pred,weight=model.predictions(sample,priors)
    log=np.zeros(3)
    for t,x in enumerate(sample.design):
        values=np.zeros((3,3))
        log_mass=log-log.max()
        w=np.exp(log_mass)/np.exp(log_mass).sum()
        np.testing.assert_allclose(weight[t],w,atol=1.e-12)
        for i in range(3):
            X=sample.design[:t,i]
            y=sample.response[:t,i]
            G=X.T@X+np.eye(8)
            for j,p in enumerate([np.zeros(8),priors[0][0][i],priors[1][0][i]]):
                coef=np.linalg.lstsq(np.vstack([X,np.eye(8)]),np.r_[y,p],rcond=None)[0]
                values[j,i]=coef@x[i]
            scale=.125**2*(1.+x[i]@np.linalg.solve(G,x[i]))
            log-=.5*(values[:,i]-sample.response[t,i])**2/scale
        np.testing.assert_allclose(w@values,pred['learn'][t],atol=1.e-12)
    sample.response[14:]+=50
    changed,_=model.predictions(sample,priors)
    for name,a in pred.items():
        np.testing.assert_array_equal(a[:15],changed[name][:15])


def test_history_weighting_and_real_replay():
    d=json.loads((model.ROOT/'results.json').read_text())
    for stage,score in d['summary'].items():
        assert score==model.summary(d['records'],stage)
        assert score['scores']['early']['groups']==(8 if stage in ('real','return') else 24)
        assert not score['passed']
    assert d['summary']['real']['effects']['reset']['losses']==8
