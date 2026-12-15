"""CL113. Separate forecasts on other actions from the sensor update."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import phase_response as task
from .phase_response import prior,old,H,ROOT,_read,_write,digest
from .motion_memory import Stroke,ROLES,Learner,references


def load():
    files = {Path(__file__),prior.ROOT/'results.json'}
    records,cpu = [],0.
    for k in range(4):
        path = ROOT/f'trial-{k}.json'
        files.add(path)
        meta = _read(path)
        assert all(digest(p)==v for p,v in meta['pins'].items())
        cpu += meta['cpu']
        with np.load(path.with_suffix('.npz')) as f:
            records.append(dict(f))
    d = {k:np.concatenate([r[k] for r in records]) for k in records[0] if k!='limits'}
    order = np.argsort(d['index'])
    np.testing.assert_array_equal(d['index'][order],np.arange(61))
    return {k:v[order] for k,v in d.items()},records[0]['limits'],cpu,files


def distinct(tapes):
    _,ids = np.unique(tapes.round(9).reshape(len(tapes),-1),axis=0,return_index=True)
    keep = np.zeros(len(tapes),bool)
    keep[ids] = True
    assert keep[0]
    return keep


def predict(src,d,meta,limits):
    ids = [r['launch'] for r in meta]
    practice = prior.archived({k:v[61:] for k,v in src.items()},ids[61:],limits)
    agent = Learner()
    for step in practice:
        agent.observe(step,True)
    estimates = []
    for i,tapes in enumerate(d['tapes']):
        end = d['end'][i]
        q = np.vstack([src['q0'][i,:5],d['encoder'][i,0,:end-1]])
        assert np.isfinite(q[:end-H+1]).all()
        values = []
        for u in tapes:
            step = Stroke(ids[i],False,True,False,end,q[:end-H+1],references(src['ref'][i],u,limits))
            values.append(agent.predict(step))
        estimates.append(values)
        observed = prior.archived({k:v[i:i+1] for k,v in src.items()},ids[i:i+1],limits)
        if observed:
            agent.observe(observed[0])
    pred = np.array(estimates)
    forecast = _read(prior.ROOT/'results.json')['panels']['original']['pred']
    ok = np.isfinite(d['encoder'][np.arange(61),0,d['end']-1]).all(1)
    np.testing.assert_allclose(pred[ok,0],forecast,rtol=0.,atol=1.e-10)
    return pred


def score(arm,d,pred,high):
    n,m = d['win'].shape
    keep = np.stack([distinct(u) for u in d['tapes']])
    end = d['end']
    actual = d['encoder'][np.arange(n),:,end-1]
    ids = np.arange(n)
    y = arm.pose(actual.reshape(-1,5)).reshape(n,m,6)
    f = arm.pose(pred.reshape(-1,5)).reshape(n,m,len(ROLES),6)
    valid = np.isfinite(actual).all(2)
    missing = np.flatnonzero(~valid.all(1)).tolist()
    impact = (d['approach'][:,:,18]==1)&(d['approach'][:,:,0]*60<=end[:,None]+1.e-8)
    active = valid&keep&valid[:,:1]
    active[:,0] = False
    clean = active&~impact&~impact[:,:1]
    err = f-y[:,:,None,:]
    change = err-err[:,:1]
    zero = y[:,:1]-y
    def mean(values,mask):
        q = mask.sum(1)
        return np.where(mask,values,0.).sum(1)/np.maximum(q,1)
    blocks = {}
    for label,b in [('all',active),('clean',clean)]:
        take = b.any(1)
        summary = {}
        for j,name in enumerate((*ROLES,'zero')):
            delta = change[:,:,j] if name!='zero' else zero
            center = mean(np.linalg.norm(delta[:,:,:3],axis=2)*1000,b)
            angle = mean(np.linalg.norm(delta[:,:,3:],axis=2),b)
            absolute = err[:,:,j] if name!='zero' else zero
            total = mean(np.linalg.norm(absolute[:,:,:3],axis=2)*1000,b)
            summary[name] = dict(mm=float(center[take].mean()),normal=float(angle[take].mean()),
                           absolute_mm=float(total[take].mean()) if name!='zero' else None,
                           first=float(center[take&(ids<25)].mean()),last=float(center[take&(ids>=25)].mean()))
        def better(k):
            return all(summary[k]['mm']<=summary[v]['mm']*.85 and
                       all(summary[k][g]<summary[v][g] for g in ('first','last')) for v in ('zero','constant'))
        blocks[label] = dict(n=int(take.sum()),actions=int(b.sum()),metrics=summary,
                             advance=[k for k in ROLES if better(k)])
    def coverage(y):
        orig,anywin = y[:,0],y.any(1)
        gained = ~orig&anywin
        return dict(old=int(orig.sum()),any=int(anywin.sum()),gains=ids[gained].tolist(),
                    higher=ids[high&gained].tolist(),lower=ids[~high&gained].tolist(),
                    changes=[[int((~orig&r).sum()),int((orig&~r).sum())] for r in y.T])
    stable = d['win']&d['stress'].all(2)
    paired = coverage(stable)
    return dict(forecast=blocks,legal=coverage(d['win']),paired=paired,unique=int(keep.sum()),
                missing=missing,early=int(impact.sum()),calls=int(n*m+2*d['win'].sum()),
                advance=len(paired['gains'])>=4 and len(paired['higher'])>=2)


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    d,limits,cpu,files = load()
    files.update([Path(body.__file__),body.MODEL])
    meta = _read(old.base.ROOT/'cases.json')['rows']
    src,_ = prior.payload.load('original')
    pred = predict(src,d,meta,limits)
    result = score(body.Arm(),d,pred,np.array([not r['low'] for r in meta[:61]]))
    return dict(**result,cpu=cpu,analysis=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('pins','forecast')})
    for k,r in d['forecast'].items():
        print(k,r['n'],r['actions'],r['advance'],{x:round(y['mm'],2) for x,y in r['metrics'].items()})
