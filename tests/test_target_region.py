import json
from hashlib import sha256
import subprocess
import numpy as np
from scripts.continual import target_region_score as audit, third_speed as speed

study=audit.study


def test_speed_only_from_full_gaussian():
    r=np.random.default_rng(825)
    inputs=[]
    for h in (.45,1.,2.5,7.35,11.19):
        w=r.normal(0,.25,(3,8))
        pending=r.normal(0,.1,5)
        inputs.append([dict(pending=pending.tolist(),demand=.23),w.tolist(),h])
    js="""
    const {freePitch}=require('./scripts/continual/target_region.cjs');
    const args=JSON.parse(require('fs').readFileSync(0,'utf8'));
    process.stdout.write(JSON.stringify(args.map(a=>freePitch(...a))));
    """
    results=json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(inputs),text=True))
    for (out,w,h),value in zip(inputs,results,strict=True):
        age=h-np.arange(np.ceil(h))
        angle=[]
        X=[]
        for i,f in enumerate(w):
            angle.extend(np.clip(age[:,None]-np.arange(8),0,1)@f)
            for t in age:
                columns=[]
                for taps in speed.TAPS:
                    impulse=np.convolve(f,taps)
                    gain=np.interp(t,np.arange(len(impulse)+2)-.5,np.r_[0,impulse,0])
                    columns.append(gain*speed.LEVER[i]*30)
                X.append(columns)
        X=np.array(X)
        u=np.linalg.solve(X@X.T+4*.016**2*np.eye(len(X)),X@(.23-np.array(out['pending'][1:])))
        assert abs(out['pending'][0]+np.dot(angle,u)-value)<1e-9


def test_actuation_and_registered_stop():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(p).read_bytes()).hexdigest()==digest for p,digest in d['hashes'].items())
    assert all(d[k]==v for k,v in audit.grade(d['groups'],d['waits']).items())
    changed=[r['region'] for r in d['groups']['region'] if r['region']['first'] is not None]
    assert len(changed)==23 and sum(r['eligible'] for r in changed)==339
    assert d['motion'] and not d['behavior']
    assert d['effects']['departure']['pair_trim']==d['effects']['departure']['triple_trim']==0
