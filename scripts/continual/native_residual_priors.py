"""CL823. Native-clock motor prediction with reusable residual priors."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
import numpy as np
from . import phase_transfer as stream, real_envelope as logs

ROOT=Path('artifacts/cl823_motor_evidence')
TABLE_STEP=np.rad2deg(.8*stream.STRIDE)
DESK_STEP=8*stream.TICK


@dataclass
class Motion:
    design: np.ndarray
    response: np.ndarray
    command: np.ndarray
    scale: float

    def __getitem__(self,i):
        return Motion(self.design[i],self.response[i],self.command[i],self.scale)


def previous(values):
    return np.concatenate((np.zeros_like(values[:1]),values[:-1]))


def signals(du,dq,gap,step):
    # Commands and movements in degrees per native interval. At t, dq[t]
    # is unavailable. The gap uses the previous target and the present reading.
    cmd=stream.history(du,du)[:,:,:8]
    v=previous(dq)
    x=np.concatenate((cmd[:,:,:5],np.stack((gap,v,previous(v)),axis=2)),axis=2)
    return Motion(x/step,(dq-v)/step,cmd,step)


def desk(rows):
    du,dq=rows.x[:,:,0],rows.y
    return signals(du,dq,previous((du-dq).cumsum(axis=0)),DESK_STEP)


def desk_log(record):
    u,q=map(lambda a:logs.counts(a)*stream.TICK,(record.target,record.encoder))
    return signals((u-previous(u))[:-1],np.diff(q,axis=0),(previous(u)-q)[:-1],DESK_STEP)


def point(p):
    q,ref=np.asarray([o[2:] for o in p['obs']]).transpose(1,0,2)[:,:,1:4]
    u=np.asarray(p['actions'])[:,1:4]
    sent=np.clip(ref+stream.STRIDE*u,stream.LOW,stream.HIGH)
    np.testing.assert_allclose(sent[:-1],ref[1:],atol=1.e-12,rtol=0.)
    return signals(np.rad2deg((sent-ref)[:-1]),np.rad2deg(np.diff(q,axis=0)),
                   np.rad2deg((ref-q)[:-1]),TABLE_STEP)


def game(g):
    rows=[point(p) for p in g['points']]
    return Motion(*(np.concatenate([getattr(x,k) for x in rows]) for k in
                    ('design','response','command')),TABLE_STEP)


def prefix(x,y):
    return previous((x[:,:,:,None]*x[:,:,None,:]).cumsum(0)),previous((x*y[:,:,None]).cumsum(0))


def prior(m):
    x,y=m.design,m.response
    gram=np.einsum('tai,taj->aij',x,x)
    rhs=np.einsum('tai,ta->ai',x,y)
    local=np.linalg.solve(gram+np.eye(8),rhs[...,None])[...,0]
    pooled=np.linalg.solve(gram.sum(axis=0)+np.eye(8),rhs.sum(axis=0))
    return local,np.tile(pooled,(3,1))


def local_taps(m):
    y=m.scale*(m.response+m.design[:,:,6])
    G,b=prefix(m.command,y)
    w=np.linalg.solve(G+.25*np.eye(8),(b+.25*stream.PRIOR[:8])[...,None])[...,0]
    return (w*m.command).sum(axis=-1)/m.scale-m.design[:,:,6]


def mixture(pred,y,leverage):
    # Use pre-readout evidence only. Model-independent variance cancels
    # from likelihood ratios. Equal initial mass, one assignment per arm.
    loss=.5*((pred-y[None])**2/(1.+leverage)[None]).sum(axis=-1)/(.125**2)
    mass=-previous(loss.T.cumsum(axis=0))
    weights=np.exp(mass-mass.max(axis=1,keepdims=True))
    weights/=weights.sum(axis=1,keepdims=True)
    return np.einsum('tm,mta->ta',weights,pred),weights


def predictions(m,memories):
    x,y=m.design,m.response
    G,b=prefix(x,y)
    h=np.linalg.solve(G+np.eye(8),x[...,None])[...,0]
    leverage=(h*x).sum(axis=-1)
    priors=[np.zeros((3,8))]+[v[0] for v in memories]
    params=np.stack([*priors,np.roll(priors[-1],-1,axis=0),memories[-1][1]])
    fit=np.einsum('tai,mai->mta',h,params)+(h*b).sum(axis=-1)[None]
    raw=np.einsum('tai,mai->mta',x,params[:-2])
    all_pred=fit[:-2]
    result,mass=mixture(all_pred,y,leverage)
    swap=lambda k:mixture(np.concatenate([all_pred[:-1],fit[k:k+1]]),y,leverage)[0]
    data=dict(learn=result,reset=mixture(all_pred[:-1],y,leverage)[0],
              rotated=swap(len(priors)),pooled=swap(len(priors)+1),
              frozen=raw.mean(0),reweight=mixture(raw,y,leverage)[0],
              uniform=all_pred.mean(0),latest=all_pred[-1],fresh=fit[0],
              velocity=np.zeros_like(y),hold=-x[:,:,6],taps=local_taps(m))
    return data,mass


def assess(m,memories,selection=slice(None),restart=False):
    estimates,masses=predictions(m,memories)
    out={k:v[selection] for k,v in estimates.items()}
    response=m[selection]
    if restart:
        out['restart']=predictions(response,memories)[0]['learn']
    # Evaluate in physical units. Holds and changes here refer to each
    # individual pitch target. Reversal labels are strictly retrospective.
    err={k:np.abs(v-response.response)*m.scale for k,v in out.items()}
    eligible=np.any(response.command!=0.,axis=(1,2))
    ii=np.flatnonzero(eligible)
    velocity=response.design[:,:,6]*m.scale
    future=velocity+response.response*m.scale
    reversal=((velocity*future<0)&(np.abs(velocity)>=2*stream.TICK)&(np.abs(future)>=2*stream.TICK))
    moved=response.command[:,:,0]!=0.
    masks=dict(first=ii[:1],early=ii[:5],all=ii,held=~moved&eligible[:,None],
               changed=moved&eligible[:,None],reversal=reversal&eligible[:,None])
    scores={k:{a:float(e[idx].mean()) for a,e in err.items()} for k,idx in masks.items()
            if err['learn'][idx].size}
    mass=masses[selection]
    return dict(n=len(eligible),supported=len(ii),reversals=int((reversal&eligible[:,None]).sum()),
                scores=scores,initial=mass[0].tolist(),after=mass[ii[4]+1].tolist()
                if len(ii)>=5 and ii[4]+1<len(mass) else None)


def summary(records,stage):
    groups={}
    key={'real':'activation','return':'held'}.get(stage,'parent')
    for r in records:
        groups.setdefault(r[key],[]).append(r[stage])
    def grouped(items):
        return np.array([np.mean(a,axis=0) for a in items if len(a)])
    arms=list(records[0][stage]['scores']['early'])
    sections={}
    for mask in ('first','early','all','changed','held','reversal'):
        rows=grouped([[[r['scores'][mask][a] for a in arms] for r in g if mask in r['scores']]
                      for g in groups.values()])
        if not len(rows):
            continue
        sections[mask]=dict(groups=len(rows),**dict(zip(arms,rows.mean(axis=0).tolist(),strict=True)))
        if mask=='early':
            def difference(x):
                return dict(wins=int((x>1e-12).sum()),losses=int((x< -1e-12).sum()),
                            trim=float((x.sum()-x.max())/(len(x)-1)))
            effects={name:difference(rows[:,i]-rows[:,0]) for i,name in enumerate(arms[1:],1)}
    early,all_=sections['early'],sections['all']
    checks={k:early['learn']<=.9*early[k] for k in ('reset','frozen','rotated','taps','velocity')}
    checks.update({k:early['learn']<early[k] for k in ('uniform','pooled','fresh')})
    checks.update(trim=effects['reset']['trim']>0,full=all_['learn']<=all_['reset'])
    return dict(scores=sections,effects=effects,tests=checks,passed=all(checks.values()),
                total=sum(r[stage]['n'] for r in records),supported=sum(r[stage]['supported'] for r in records),
                reversals=sum(r[stage]['reversals'] for r in records),
                mass={k:grouped([[r[k] for r in g if r[k] is not None] for g in groups.values()]).mean(0).tolist()
                      for k in ('initial','after')})


def study():
    a,b,drops,hashes=stream.inputs()
    logs_by_id=logs.public_rows()[0]
    hashes[logs.PUBLIC]=sha256(subprocess.check_output(['git','show',logs.PUBLIC])).hexdigest()
    records=[]
    for i,(parent,child,(first,pref,second,both)) in enumerate(drops):
        donor=prior(game(a[i]))
        m=desk(both)
        j=i%8
        n=len(pref.x)
        assert n+len(second.x)==len(both.x)
        records.append(dict(parent=parent,child=child,activation=51+j,held=b[j]['points'][0]['card']['id'],
                            first=assess(m[:len(first.x)],[donor]),
                            second=assess(m,[donor],slice(n,None),restart=True),
                            real=assess(desk_log(logs_by_id[51+j][0]),[donor]),
                            **{'return':assess(game(b[j]),[donor,prior(m)])}))
    return dict(hashes=hashes,records=records,summary={k:summary(records,k) for k in
                                                       ('first','second','return','real')})


if __name__=='__main__':
    start=process_time()
    results=study()
    (ROOT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    for k,s in results['summary'].items():
        print(k,s['passed'],{a:round(v,5) for a,v in s['scores']['early'].items()},s['mass'])
    print('CPU',process_time()-start)
