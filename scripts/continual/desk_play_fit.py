"""CL827. Offline mechanical replay of public positions and delivered targets."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import csv
import json
from pathlib import Path
import subprocess
from time import process_time
import numpy as np
from . import real_envelope as base

ROOT=Path('artifacts/cl827_desk_play_fit')
GAIN=np.array(json.loads(base.GAIN.read_text())['gain'])
RADII=(0,2,4,8)
NAMES=('quiet','original','fitted','play')


@dataclass
class Activation:
    index: int
    ms: np.ndarray
    u: np.ndarray
    q: np.ndarray
    last: int


def read():
    data=subprocess.check_output(['git','show',base.PUBLIC])
    rows=list(csv.DictReader(data.decode().splitlines()))
    def tape(i):
        g=[r for r in rows if int(r['id'])==i]
        def angles(prefix):
            return base.counts(np.array([[float(r[prefix+'_'+a+'_deg']) for a in base.AXES] for r in g]))
        return Activation(i,np.array([float(r['read_ms']) for r in g]),angles('cmd'),angles('enc'),
                          max(j for j,r in enumerate(g) if int(r['wrote'])))
    return [tape(i) for i in range(41,59)],sha256(data).hexdigest()


def play(u,r):
    state=np.zeros(3)
    z=[]
    for x in u:
        state=np.clip(state,x-r,x+r)
        z.append(state)
    return np.stack(z)


def design(u):
    return np.stack([base.response(play(u,r),GAIN,False) for r in RADII],axis=2)


def simplex(X,y):
    n=len(RADII)
    gram=X.T@X+np.diag([0.,1.,1.,1.])
    rhs=X.T@y
    # Test the equality optimum on each nonempty face of this 3-simplex.
    choices=[]
    for size in range(1,n+1):
        for index in combinations(range(n),size):
            G=np.ones((size+1,size+1))
            G[:-1,:-1]=gram[np.ix_(index,index)]
            G[-1,-1]=0.
            w=np.linalg.solve(G,np.r_[rhs[list(index)],1.])[:-1]
            if min(w)>=-1.e-10:
                z=np.zeros(n)
                z[list(index)]=np.maximum(0.,w)
                choices.append(z)
    return min(choices,key=lambda x:x@gram@x-2*rhs@x)


def fit(training):
    designs=[design(t.u) for t in training]
    def stack(records):
        return np.concatenate([b for v in records for b in (v,np.diff(v,axis=0))])
    x=stack(designs)
    y=stack([t.q for t in training])
    gain=np.clip((x[:,:,0]*y).sum(0)/(x[:,:,0]**2).sum(0),0,1)
    weights=np.array([simplex(x[:,i],y[:,i]) for i in range(3)])
    return gain,weights


def replay(t,gain,weights):
    x=design(t.u)
    a=x[:,:,0]
    return {k:np.floor(y+.5).astype(int) for k,y in zip(NAMES,(
        a,a*GAIN[:,-1],a*gain,(x*weights).sum(axis=2)),strict=True)}


def events(actual,pred,mask):
    a,b=actual[mask],pred[mask]
    high,risk=np.abs(a)>=2,np.abs(b)>=2
    return dict(n=a.size,observed=int(high.sum()),path=int(np.abs(a).sum()),
                predicted=int(np.abs(b).sum()),error=int(np.abs(a-b).sum()),
                misses=int((high&~risk).sum()),opposite=int((high&risk&(a*b<0)).sum()),
                false=int((~high&risk).sum()))


def turns(moved,held):
    prior=np.zeros(3)
    counts=np.zeros(3,dtype=int)
    for hit,dq in zip(held,moved,strict=True):
        if not hit:
            prior.fill(0.)
            continue
        mask=np.abs(dq)>=2
        counts[mask]+=np.sign(dq[mask])*prior[mask]<0
        prior[mask]=np.sign(dq[mask])
    return counts.tolist()


def compare(t,q):
    held=np.r_[False,~np.any(np.diff(t.u[:-1],axis=0),axis=1)]
    idx=np.arange(len(held))
    age=t.ms[:-1]-t.ms[np.maximum.accumulate(np.where(held,0,idx))]
    a,b=np.diff(t.q,axis=0),np.diff(q,axis=0)
    masks=dict(held=held,changed=~held,late=held&(age>=100.),final=idx>=t.last)
    onset=lambda v:base.onset(t.ms,t.u[:,0]*base.STEP,v[:,0]*base.STEP)
    return dict(index=t.index,position=float(np.abs(t.q[1:]-q[1:]).mean()*base.STEP),
                onset_ms=[onset(t.q),onset(q)],turns=turns(b,held),observed_turns=turns(a,held),
                first=[a[0].tolist(),b[0].tolist()],observed=t.q.tolist(),replay=q.tolist(),
                **{name:events(a,b,mask) for name,mask in masks.items()})


def summary(rows):
    totals={k:{j:sum(r[k][j] for r in rows) for j in rows[0][k]} for k in ('held','changed','late','final')}
    return dict(**totals,position=float(np.mean([r['position'] for r in rows])),
                turns=np.sum([r['turns'] for r in rows],axis=0).tolist(),
                observed_turns=np.sum([r['observed_turns'] for r in rows],axis=0).tolist(),
                absolute_final=sum(abs(r['final']['predicted']-r['final']['path']) for r in rows),
                first=sum(any(r['first'][1]) for r in rows))


def report():
    tapes,digest=read()
    gain,weights=fit(tapes[:10])
    rows={k:[] for k in NAMES}
    for t in tapes[10:]:
        for k,v in replay(t,gain,weights).items():
            rows[k].append(compare(t,v))
    main={k:summary([r for r in z if r['index']!=56]) for k,z in rows.items()}
    p,q=main['play'],main['quiet']
    tests=dict(held=p['held']['error']<=.9*q['held']['error'],
               gains=all(p['held']['error']<main[k]['held']['error'] for k in ('original','fitted')),
               changed=p['changed']['error']<=q['changed']['error'],late=p['late']['false']<=q['late']['false'],
               final=p['absolute_final']<=q['absolute_final'],position=p['position']<=q['position'])
    return dict(main=main,all={k:summary(z) for k,z in rows.items()},
                calibration={k:summary([z[5]]) for k,z in rows.items()},rows=rows,tests=tests,
                gain=gain.tolist(),weights=weights.tolist(),digest=digest,passed=all(tests.values()))


if __name__=='__main__':
    start=process_time()
    d=report()
    (ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    for k,s in d['main'].items():
        print(k,s['held'],s['changed']['error'],s['position'],s['absolute_final'],s['turns'])
    print(d['gain'],d['weights'],d['tests'],'CPU',process_time()-start)
