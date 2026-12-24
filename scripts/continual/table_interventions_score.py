"""CL840. Compare the effects of changing an action at identical prefixes."""
from collections import Counter
from hashlib import sha256
from time import process_time
import gzip
import json
import numpy as np
from . import table_interventions as source

ROOT=source.ROOT
COSTS=('excess','acceleration')
TERMS=np.triu_indices(6)


def signals(q,t,p,unit):
    return np.array([q[t]-q[t-p],q[t-p]-q[t-2*p]])/unit


def cost(path,prior,scale):
    v=np.diff(path)/scale
    return np.array([abs(v).sum()-abs(v.sum()),(np.diff(v,prepend=prior)**2).sum()])


def collect(slot):
    src=source.PRACTICE/f'case-{slot}.json.gz'
    archive=json.load(gzip.open(src))
    doc=json.load(gzip.open(ROOT/f'table-{slot}.json.gz'))
    assert doc['sha256']==sha256(src.read_bytes()).hexdigest() and doc['slot']==slot
    rows=[]
    counts=Counter()
    for point,row in zip(doc['records'],archive['rows'],strict=True):
        assert row['id']==point['id'] and row['leg']==point['leg']
        ref=source.references(row['ref'],row['u'][-1])
        q=np.array(row['q'][-1])[:,1:4]
        options={}
        for info,_,reason in source.variants(row):
            if reason is None:
                options[info]=True
            else:
                counts[reason]+=1
        for c in point['contrasts']:
            t,a,p,s=(c[k] for k in ('t','axis','period','sign'))
            assert options.pop((t,a,p,s))
            alt=np.array(c['q'])[:,a]
            assert abs(q[t,a]-alt[0])<1.e-10
            du=(ref[t+1,a]-ref[t,a])/source.STEP
            gap=(ref[t,a]-q[t,a])/source.STEP
            dq=signals(q[:,a],t,p,source.STEP)
            x=np.r_[du,signals(ref[:,a],t,p,source.STEP),gap,dq]
            facts=cost(q[t:t+7:p,a],dq[0],source.STEP)
            other=cost(alt[::p],dq[0],source.STEP)
            rows.append(dict(slot=slot,id=point['id'],leg=point['leg'],tick=t,period=p,axis=a,
                             sign=s,x=x.tolist(),change=s*.25,facts=facts.tolist(),delta=(other-facts).tolist(),
                             original=point['legal'],modified=c['legal']))
        counts['truncated']+=len(options)
    assert counts==Counter(doc['excluded'])
    return rows,counts


def quadratic(x):
    i,j=TERMS
    return x[...,i]*x[...,j]


def design(x,du):
    alt=x.copy()
    alt[...,0]+=du
    return (quadratic(alt)-quadratic(x))[...,:6]


def arrays(rows):
    return tuple(np.array([r[k] for r in rows]) for k in ('x','change','facts','delta'))


def fit(rows):
    x,du,facts,y=arrays(rows)
    def ridge(a,b):
        return np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@b)
    # One observational label per unmodified context, irrespective of how
    # many directions were feasible for that command.
    ids=[tuple(r[k] for k in ('id','leg','tick','period','axis')) for r in rows]
    first={}
    for j,i in enumerate(ids):
        first.setdefault(i,j)
    indices=list(first.values())
    observation=ridge(quadratic(x[indices]),facts[indices])
    return dict(causal=ridge(design(x,du),y).tolist(),observed=observation[:6].tolist(),
                n=len(rows),unique=len(indices))


def scores(model,x,du):
    z=design(x,du)
    def broadcast(v):
        return np.stack((v,v),axis=-1)
    return dict(causal=z@model['causal'],observed=z@model['observed'],
                velocity=broadcast(z[...,0]),acceleration=broadcast(z[...,0]-2*z[...,1]))


def comparison(pred,y,ids):
    good=pred< -1.e-10
    valid=(abs(y)>1.e-10)&(abs(pred)>1.e-10)
    gains=sorted([(float(y[good&(ids==i)].sum()),int(i)) for i in set(ids.tolist())])
    return dict(correlation=float(np.corrcoef(pred,y)[0,1]),decisive=int(valid.sum()),
                correct=int((valid&(y*pred>0)).sum()),selected=int(good.sum()),
                improved=int((good&(y< -1.e-10)).sum()),worse=int((good&(y>1.e-10)).sum()),
                net=float(y[good].sum()),best=list(gains[0]),worst=list(gains[-1]),
                trimmed=float(y[good].sum()-gains[0][0]))


def evaluate(rows):
    test=[r for r in rows if r['slot']==3]
    ids=np.array([r['id'] for r in test])
    overlap=set(ids)&{r['id'] for r in rows if r['slot']!=3}
    train=[r for r in rows if r['slot']!=3 and r['id'] not in overlap]
    model=fit(train)
    x,du,_,delta=arrays(test)
    predictions=scores(model,x,du)
    tests={}
    metrics={}
    for j,key in enumerate(COSTS):
        d={k:comparison(v[:,j],delta[:,j],ids) for k,v in predictions.items()}
        v=d['causal']
        tests[key]=v['correlation']>=.35 and v['correlation']>max(
            r['correlation'] for k,r in d.items() if k!='causal') and v['trimmed']<0.
        metrics[key]=d
    return dict(model=model,tests=tests,metrics=metrics,held=len(test),launches=len(set(ids)),
                overlap=sorted(map(int,overlap)),changed=sum(r['modified']!=r['original'] for r in rows))


def report():
    rows=[]
    excluded=Counter()
    for slot in range(4):
        sample,counts=collect(slot)
        rows+=sample
        excluded.update(counts)
    return dict(excluded=dict(excluded),n=len(rows),periods={str(p):evaluate([
        r for r in rows if r['period']==p]) for p in (1,2)})


if __name__=='__main__':
    start=process_time()
    d=report()
    (ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['n'],d['excluded'])
    for k,v in d['periods'].items():
        print(k,v['held'],v['overlap'],v['tests'])
        for a,b in v['metrics'].items():
            print(a,[(u,round(q['correlation'],3),round(q['trimmed'],3)) for u,q in b.items()])
    print('CPU',process_time()-start)
