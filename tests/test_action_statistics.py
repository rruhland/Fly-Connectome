from hashlib import sha256
import json
import subprocess
import numpy as np
from scripts.continual import action_statistics as study


def test_training_and_archived_outcomes():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(p).read_bytes()).hexdigest()==h for p,h in d['hashes'].items())
    assert study.grade(d)==d['tests'] and not d['passed']
    old=json.loads((study.ROOT/'prior.json').read_text())
    fit=study.fit()
    for k in ('A','Q','XX'):
        np.testing.assert_allclose(fit[k],old[k],atol=1.e-12)
    assert abs(np.trace(old['Q'])-3.)<1.e-12 and old['n']==4162
    assert d['effects']['body']['pair_losses']==2 and len(d['waits'][study.ROLE])==6


def test_innovation_covariance_against_dense_conditioning():
    js="""
    const {select}=require('./scripts/continual/action_statistics.cjs');
    const {coupled}=require('./scripts/continual/common_lift.cjs');
    const {Surface,lever}=require('./scripts/continual/face_response.cjs');
    const bank=require('./artifacts/cl758_table_tool/prior.json');
    const {w,hist,h,model}=JSON.parse(require('fs').readFileSync(0,'utf8'));
    const surf=new Surface('encoder');surf.add(0,[0,0,0],[]);
    const out=coupled(surf,bank,w,hist,[0,0,0],h,.1,.18);
    Object.assign(out,{aim:.1,demand:.18});
    console.log(JSON.stringify({lever,out,chosen:select(out,w,hist,h,model)}));
    """
    rng=np.random.default_rng(838)
    bank=np.array(json.loads(study.Path('artifacts/cl758_table_tool/prior.json').read_text()))
    taps=np.diff(np.pad(bank,((0,0),(1,1))),axis=1)
    taps[:,0]+=1.
    for h,identity in [(1.25,True),(.4,False),(6.8,False)]:
        n=int(np.ceil(h))
        model=study.fit()
        if identity:
            model=dict(A=np.zeros((3,3)).tolist(),Q=np.eye(3).tolist())
        w=rng.normal(size=(3,8))*.25
        hist=rng.normal(size=(3,8))*.1
        data=dict(w=w.tolist(),hist=hist.tolist(),h=h,model=model)
        raw=subprocess.check_output(['node','-e',js],text=True,input=json.dumps(data))
        result=json.loads(raw)
        if identity:
            np.testing.assert_allclose(result['chosen'],result['out']['change'],atol=1.e-10)
        A,Q=np.array(model['A']),np.array(model['Q'])
        lift=np.array([[np.convolve(u,t) for u in w] for t in taps])
        F=np.empty((5,n,3))
        for k in range(n):
            F[0,k]=w@np.clip(h-k-np.arange(8),0.,1.)
            F[1:,k]=(lift@np.maximum(1.-abs(h-k-.5-np.arange(lift.shape[-1])),0.))*.03*result['lever']
        F=F.reshape(5,3*n)
        # Stack all increments here as an independent algebra check only.
        L=np.linalg.inv(np.eye(n*3)-np.kron(np.eye(n,k=-1),A))
        C=L@np.kron(np.eye(n),Q)@L.T
        m=L@np.r_[A@hist[:,0],np.zeros(3*n-3)]
        gap=np.r_[.1,[.18]*4]-result['out']['pending']-F@m
        z=np.linalg.solve(F@C@F.T+np.diag([.35**2]+[.032**2]*4),gap)
        np.testing.assert_allclose(result['chosen'],(m+C@F.T@z)[:3],atol=1.e-10)
