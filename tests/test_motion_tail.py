from hashlib import sha256
import json
import subprocess
import numpy as np
from scripts.continual import motion_tail_score as audit, third_speed as speed

study=audit.study


def reference(out,w,history,h,velocity,role):
    # Full batch normal equations, independent of the low-dimensional
    # implementation. Stack all three joint responses and every time lag.
    n=int(np.ceil(h))
    tasks=5
    target=np.array([out['aim']]+[out['demand']]*4)-out['pending']
    P=np.eye(3*n)
    b=np.zeros(3*n)
    X=np.zeros((tasks,n*3))
    for i,f in enumerate(w):
        part=slice(i*n,(i+1)*n)
        age=h-np.arange(n)
        X[0,part]=np.clip(age[:,None]-np.arange(len(f)),0,1)@f
        for j,d in enumerate(speed.TAPS):
            filt=np.convolve(d,f)
            X[j+1,part]=np.interp(age,np.arange(len(filt)+2)-.5,np.r_[0,filt,0])*speed.LEVER[i]*30
        kernel={'fixed':[0,.25,.5,.25,0,0,0,0],'command':[1]}.get(role,f)
        v0=history[i][0] if role=='command' else velocity[i]
        lam={'zero':0,'command':.5}.get(role,4.)
        v=np.convolve(np.r_[history[i][::-1],np.zeros(n)],kernel)[8:]
        E=np.array([np.convolve(x,kernel) for x in np.eye(n)]).T
        change=np.diff(v,prepend=v0,append=0)
        D=np.diff(E,axis=0,prepend=np.zeros((1,n)),append=np.zeros((1,n)))
        P[part,part]+=lam*D.T@D
        b[part]-=lam*D.T@change
    S=np.diag([.35**-2]+[.016**-2/4]*4)
    return np.linalg.solve(P+X.T@S@X,b+X.T@S@target)[::n]


def test_full_conditioning_and_zero_precision():
    rng=np.random.default_rng(820)
    batch=[]
    for h in [.21,.99,1.,2.5,4.03,8.,12.2]:
        w=rng.normal(.1,.2,(3,8)).tolist()
        u=rng.uniform(-.7,.7,(3,8)).tolist()
        v=rng.uniform(-.4,.4,3).tolist()
        batch.append([w,u,h,v])
    js="""
    const {select}=require('./scripts/continual/motion_tail.cjs');
    const {Surface}=require('./scripts/continual/face_response.cjs');
    const {coupled}=require('./scripts/continual/common_lift.cjs');
    const bank=require('./artifacts/cl758_table_tool/prior.json');
    const surface=new Surface("encoder");
    surface.add(0,[0,0,0],[]);
    const req=JSON.parse(require('fs').readFileSync(0,'utf8'));
    const rows=req.map(([w,u,h,v])=>{
      const a={...coupled(surface,bank,w,u,[.2,0,-.1],h,1,.25),aim:1,demand:.25};
      return [a,...['zero','tail','fixed','command'].map(role=>select(role,a,w,u,h,v))];
    });
    process.stdout.write(JSON.stringify(rows));
    """
    data=json.loads(subprocess.check_output(['node','-e',js],text=True,input=json.dumps(batch)))
    for inputs,(out,*acts) in zip(batch,data,strict=True):
        np.testing.assert_allclose(out['change'],acts[0],rtol=0,atol=1e-10)
        for role,change in zip(('zero',*study.ROLES),acts,strict=True):
            np.testing.assert_allclose(change,reference(out,*inputs,role),rtol=0,atol=1e-10)


def test_received_velocity_and_comparisons():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(p).read_bytes()).hexdigest()==digest for p,digest in d['hashes'].items())
    for g in range(4):
        for r in audit.previous.sim.play.read(study.path(g)):
            q=np.array([v['measured'][1:4] for v in r['trace']])
            tick=audit.previous.scoring.TICK
            diffs=np.diff(np.rint(q/tick)*tick,axis=0)
            for t,dq in zip(r['trace'][1:],diffs,strict=True):
                if t['readout']:
                    np.testing.assert_allclose(t['readout']['velocity'],dq,rtol=0,atol=1e-12)
    assert all(d[k]==v for k,v in audit.grade(d['groups'],d['waits']).items())
    assert d['effects']['departure']['net']==-1 and d['effects']['departure']['triple']==2
    assert not d['behavior'] and not d['motion']
