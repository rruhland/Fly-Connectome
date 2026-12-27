"""CL1842. Retrospective stream, queried before delayed memory insertion."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import travel_attention as model, recoil_tree_timing as timing
from .recoil_tree_timing import old,util

ROOT = Path('artifacts/cl1842_travel_attention')
DOMAINS = ('table','bounce','desk')
ROLES = ('zero','last','reset','recent','shared','absolute','no_context','own','fixed',
         'no_table','no_bounce','no_desk')


def records(data):
    rows = []
    for m,(g,k,j,key,u,q) in enumerate(data):
        state = model.History()
        assert len(q)==len(u)+1
        u,q = u/old.STEP,q/old.STEP
        for i in range(len(q)-2):
            x,a,c = state.query(u[i],q[i])
            # Future target only appears in the memory when its final encoder arrives.
            rows.append(dict(g=g,kind=k,j=j,key=key,m=m,i=i,x=x,a=a,c=c,y=q[i+2]-q[i]))
    return rows


def forecast(data):
    rows = records(data)
    X,A,C,Y,M,T,G,K = [np.array([r[key] for r in rows]) for key in ('x','a','c','y','m','i','g','kind')]
    R = X/A[:,None]
    output = []
    # Batched distance calculations only span current and earlier movements.
    for lo in range(0,len(rows),64):
        hi = min(len(rows),lo+64)
        s = slice(lo,hi)
        dc = model.distance(C[s],C[:hi])
        dr = model.distance(R[s],R[:hi])
        ab = model.distance(X[s]/12.,X[:hi]/12.)+dc
        for a,t in enumerate(range(lo,hi)):
            r = rows[t]
            last = M[:t]==r['m']
            eligible = (~last)|(T[:t]+2<=r['i'])
            ratio = A[t]/A[:t]
            estimates = dict(zero=np.zeros(3),last=2.*X[t,9:12])
            base = dr[a,:t]+dc[a,:t]
            options = dict(reset=last,recent=M[:t]>=M[t]-1,shared=True,absolute=True,
                           no_context=True,own=K[:t]==K[t],fixed=G[:t]<2,
                           **{'no_'+k:K[:t]!=k for k in DOMAINS})
            for role,keep in options.items():
                d = ab[a,:t] if role=='absolute' else dr[a,:t] if role=='no_context' else base
                estimates[role] = model.retrieve(d,Y[:t],ratio,eligible&keep,role!='absolute')
            meta = {key:r[key] for key in ('g','kind','j','key','m','i')}
            output.append(dict(**meta,target=Y[t],predictions=estimates))
    return output


def summarize(rows):
    out = {}
    for domain in DOMAINS:
        z = [q for q in rows if q['kind']==domain]
        parts = dict(all=z,late=[q for q in z if q['g']>=2],back=[q for q in z if q['g'] and q['j']==0])
        one = {}
        for part,batch in parts.items():
            groups = {}
            for q in batch:
                err = [float(np.abs(q['predictions'][k]-q['target']).mean()) for k in ROLES]
                groups.setdefault(q['m'],[]).append(err)
            errors = {k:np.array([np.mean(v[:n],axis=0) for v in groups.values()])
                      for k,n in [('first',1),('early',5),('all',None)]}
            metrics = {k:dict(zip(ROLES,x.mean(axis=0),strict=True)) for k,x in errors.items()}
            a = errors['early']
            delta = a-a[:,[ROLES.index('shared')]]
            worst = ((delta.sum(0)-delta.max(0))/(len(a)-1)).tolist()
            one[part] = dict(n=len(groups),examples=len(batch),**metrics,worst=dict(zip(ROLES,worst,strict=True)))
        out[domain] = one
    return out


def main():
    p = old.past
    files = [Path(__file__),ROOT/'PROTOCOL.md',Path(model.__file__),Path(timing.__file__),
             Path(old.__file__),Path(old.logs.__file__),Path(p.__file__),Path(p.data.__file__),
             Path(old.simulation.__file__),p.data.TRIALS,p.data.OLD]
    raw = old.logs.recorded()
    episodes = list(old.streams(files,raw))
    assert len(episodes)==270
    paths = timing.split()
    panels = {}
    for key,counts in [('counts',True),('export',False)]:
        inputs = list(timing.adjust(episodes,paths,True,counts))
        rows = forecast(inputs)
        scores = summarize(rows)
        panels[key] = dict(rows=rows,stats=scores)
        for k in DOMAINS:
            print(key,k,len(rows),scores[k]['late']['n'],
                  [round(v,3) for v in scores[k]['late']['early'].values()],process_time(),flush=True)
    data = dict(panels=panels,cpu=process_time(),
                pins=util.pins(files)|{old.logs.SOURCE:sha256(raw.encode()).hexdigest()})
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':'),
                                 default=lambda a:a.tolist()).encode(),mtime=0))


if __name__=='__main__':
    main()
