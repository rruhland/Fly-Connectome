"""Identify short attained encoder effects from genuine matched joint perturbations."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt475_impact_policy as a, tt479_rally_choice as b
from .tt4_transfer_trial import _hash, _read, _write


ROOT=Path('artifacts/tt482_response_course');PLANT=ROOT/'attained-response.json'
DIMS=5; SAMPLE=13; HORIZONS=(4,7);SCALE=np.repeat([.025,.080,.46,.46],5)


def branch_pair(pid, tick, r, s, source):
    A=r['public'];B=s['public'];n=min(len(A),len(B),tick+SAMPLE)
    if n-tick<8:return None
    if r['actions'][:tick]!=s['actions'][:tick]:raise ValueError('Body system identification requires the same physical roll-in')
    A=A[tick:n];B=B[tick:n];n=next((i for i,(x,y) in enumerate(zip(A,B,strict=True))
                                if i>=3 and any(v[1] is None or v[1][4]>-.65 for v in (x,y))),len(A))
    if n<8:return None
    do=lambda k:np.asarray([x[k][:5] for x in A[:n]])-np.asarray([y[k][:5] for y in B[:n]])
    Q,U=do(2),do(4)
    if np.max(abs(Q[0]))>1.e-9 or np.max(abs(U[:5]))<.08:return None
    return (pid,source,Q,U)


def corpus():
    d=_read(a.ACTUAL);q=[]
    for r in d['rows']:
        z=r['case'];c=r['branches'];j=z['tick']
        for x,y in zip(c[1::2],c[::2],strict=True):
            t=branch_pair(z['id'],j,x['game'],y['game'],'signed-sagittal')
            if t is not None:q.append(t)
    for r in _read(b.BRANCH)['rows']:
        z=r['trial'];i=next(v['tick'] for v in z['decision'] if v['chosen']);p=b.source()[r['source']][r['id']][-1]
        t=branch_pair(r['id'],i,z,p,'rally-alternative')
        if t is not None:q.append(t)
    return q


def traces(q,u):
    v=np.r_[np.zeros((1,5)),np.diff(q,axis=0)]; prev=np.r_[np.zeros((1,5)),u[:-1]]
    return np.column_stack([v[:-1],q[:-1],u[:-1],prev[:-1]])/SCALE,v[1:]


def fit_rows(data):
    counts=Counter(r[0] for r in data);X=[];Y=[];W=[]
    for pid,_,q,u in data:
        x,y=traces(q,u); X.extend(x);Y.extend(y);W.extend([1./(len(x)*counts[pid])]*len(x))
    X,Y,w=map(np.asarray,(X,Y,W))
    B=np.linalg.solve(X.T@(w[:,None]*X)+.055*np.eye(X.shape[1]),X.T@(w[:,None]*Y))
    return B


def rollout(B,U):
    Q=[np.zeros(5)];v=np.zeros(5);prev=np.zeros(5)
    for u in U:
        v=(np.r_[v,Q[-1],u,prev]/SCALE)@B;Q.append(Q[-1]+v);prev=u
    return np.asarray(Q)


def learned_gain(B):
    """Rate response of the empirically fitted plant to a unit local increment."""
    return np.array([rollout(B,np.repeat(x[None],5,axis=0))[-1] for x in np.eye(5)]).T*12.


def run():
    q=corpus();G={r[0] for r in q};groups={h:[] for h in HORIZONS}
    for p in sorted(G):
        B=fit_rows([r for r in q if r[0]!=p]);
        for pid,kind,real,action in q:
            if pid!=p:continue
            estimate=rollout(B,action[:-1]);
            for h in HORIZONS:
                if h>=len(real):continue
                groups[h].append(dict(id=p,source=kind,measured=real[h].tolist(),predict=estimate[h].tolist()))
    out={}
    for h,items in groups.items():
        y,z=np.array([w['measured'] for w in items]),np.array([w['predict'] for w in items]);m=abs(y)>.008
        out[str(h)]=dict(rms=float(np.sqrt(np.mean((z-y)**2))),zero=float(np.sqrt(np.mean(y**2))),
                         material=int(m.sum()),signed=int((np.sign(y[m])==np.sign(z[m])).sum()),pairs=len(items),
                         releases=len({r['id'] for r in items}),rows=items)
    B=fit_rows(q);P=learned_gain(B);v=np.linalg.svd(P,compute_uv=False);f=out['4'];g=out['7']
    advance=bool(len(G)>=12 and f['rms']<.80*f['zero'] and g['rms']<.90*g['zero'] and f['signed']>=.72*f['material']
                 and v[-2]>.030)
    p=dict(pins={str(f):_hash(f) for f in (Path(__file__),a.ACTUAL,b.BRANCH,b.CUT,b.BASE,a.BEFORE if hasattr(a,'BEFORE') else a.PLAN)},
           pairs=len(q),releases=len(G),B=B.tolist(),body_rate_gain=P.tolist(),singular=v.tolist(),scores=out,advance=advance,
           contract='Only actual matched public encoder and issued-rate differences. Same physical prefix. Test whole release outside its fitted fold. '
                    'Conditional prediction uses the known issued signed motor sequence, not ball-placement or future candidate search in play. '
                    'No prediction labels of desired paddle contact or flight.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLANT,p)
    print('TT482 learned attained local actuation',len(q),len(G),v,[(h,{k:v for k,v in a.items() if k!='rows'}) for h,a in out.items()],advance,flush=True)
    return p


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.parse_args();run()
