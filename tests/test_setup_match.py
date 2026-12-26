import json
import subprocess

import numpy as np
import pytest

from scripts.continual import setup_match as match


def fixture():
    random = np.random.default_rng(1245)
    personal = random.normal(size=(3,8))
    bank = match.choices(personal.mean(axis=0)[None,:].repeat(3,axis=0),personal)
    u = random.normal(size=(20,3))
    return bank,u


def test_identify_permutations_with_constant_encoder_offsets():
    bank,u = fixture()
    assert len(bank)==7
    for tag,w in bank.items():
        q = np.zeros_like(u)+np.array([1.,-3.,2.])
        for i in range(1,len(q)):
            n = min(i,8)
            q[i] += (u[i-n:i][::-1]*w[:,:n].T).sum(axis=0)
        r = match.evaluate(u,q,bank)
        assert r['expanded']==tag
        assert r['loss'][tag]<1.e-12
        # The final write has no intervening encoder observation.
        a = u.copy()
        a[-1] = 777.
        assert match.evaluate(a,q,bank)==r


def test_js_association_matches_independent_numpy_fit():
    bank,u = fixture()
    q = np.cumsum(u,axis=0)
    result = match.evaluate(u,q,bank)
    packet = dict(rows=[dict(u=y.tolist(),q=x.tolist()) for x,y in zip(q,u)],
                  bank={k:v.ravel().tolist() for k,v in bank.items()})
    code = """const m=require('./scripts/continual/response_match.cjs');
const {rows,bank}=JSON.parse(require('fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(m.choose(rows,bank)));"""
    actual = json.loads(subprocess.check_output(['node','-e',code],text=True,input=json.dumps(packet)))
    assert actual['best']==result['expanded']
    assert actual['loss']==pytest.approx(result['loss'],abs=1.e-12)


def test_incomplete_or_invalid_setup():
    bank,u = fixture()
    for q in [u[:2],u[:-1],np.full_like(u,np.nan)]:
        with pytest.raises(ValueError):
            match.evaluate(u[:len(q)] if len(q)==2 else u,q,bank)


def test_recall_keeps_prefix_temporary_and_uses_each_observation_once():
    from scripts.continual.body_recall import Recall
    from scripts.continual.prefix_response import learn
    bank,u = fixture()
    q = np.cumsum(u,axis=0)
    covariance = np.eye(24)
    model = Recall(bank,covariance)
    w,report = learn(u[:6],q[:6],bank,covariance)
    a,p = model.predict(u[:6],q[:6])
    np.testing.assert_allclose(a,w['soft'])
    np.testing.assert_allclose(p,list(report['probability'].values()))
    model.predict(u[:12],q[:12])
    model.commit(u,q)
    reference = Recall(bank,covariance)
    reference.commit(u,q)
    for (v,x),(b,y) in zip(model.fits,reference.fits,strict=True):
        np.testing.assert_array_equal(v,b)
        np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(model.weights,reference.weights)


def test_fractional_update_matches_weighted_batch_regression():
    from scripts.continual.body_recall import update
    bank,u = fixture()
    q = np.cumsum(u,axis=0)
    initial = bank['mean'].ravel()
    cov = np.eye(24)*.4
    for weight in (0.,.26,1.):
        w,p = update(initial,cov,u,q,weight)
        du = np.diff(u[:-1],axis=0,prepend=np.zeros((1,3)))
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(du,((7,0),(0,0))),8,axis=0)
        x = (np.eye(3)[None,:,:,None]*windows[:,None,:,::-1]).reshape(-1,24)
        a = np.linalg.inv(cov)
        posterior = np.linalg.inv(a+weight*x.T@x)
        np.testing.assert_allclose(p,posterior,atol=1e-10)
        np.testing.assert_allclose(w,posterior@(a@initial+weight*x.T@np.diff(q,axis=0).ravel()),atol=1e-10)
