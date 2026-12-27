"""CL1677. Use drift of preceding optically observed rebounds at activation."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import motor_recourse_screen as old, gentle_film as film, contact_span_screen as span
from .contact_span import prior,train,run,motor,ref,src,fork,law,timing

ROOT = Path('artifacts/cl1677_shared_drift')
MODES = ('erase','spread','reverse','mean','latest','pool','learn','oracle')
BAND = .060


def slope(e):
    if not e['frames']:
        return None
    o = e['frames'][0]['opening']
    low = o['time']-2*o['rise']/motor.G
    points = []
    for f in e['frames']:
        for p in f['obs']['samples']:
            if p and .028<=p['t']-low<=.160 and (not points or p['t']>points[-1][0]):
                points.append([p['t'],p['y']])
    if len(points)<2 or points[-1][0]-points[0][0]<.03:
        return None
    t,y = np.array(points).T
    x = t-t.mean()
    return float(np.clip((x@y)/(x@x),-.4,.4))


def weight(past,v,mode,actual=None):
    # An empirical predictive distribution, with .06 m/s smoothing and
    # unknown spin. Keep a little weight on previously surprising cases.
    if mode in ('erase','pool') or (not past and mode!='oracle'):
        return np.ones(len(v))
    if mode=='oracle':
        if actual is None:
            return np.ones(len(v))
        means = [actual]
    elif mode=='mean':
        means = [np.mean(past)]
    elif mode=='latest':
        means = [past[-1]]
    else:
        means = np.asarray(past)*(-1 if mode=='reverse' else 1)
    proximity = np.exp(-.5*((v[:,None]-means)/BAND)**2)
    return .06+.94*proximity.mean(1)


def choices(e,state,fit,v,past,actual):
    pairs = []
    for m,mode in zip(state,MODES,strict=True):
        body = m[:24].reshape(3,8)[:,:3].sum(1)
        t,r = prior.cues(e,body)
        if t is None:
            pairs.append((0,0))
            continue
        start = fit['start']
        if mode in ('pool','learn'):
            t,start = t[1:],start[:,1:]
        q = prior.kernel(start,t)*weight(past,v,mode,actual)
        i = int(np.argmax(q@fit['backed']))
        j = 0 if r is None else int(np.argmax(prior.kernel(fit['revision'],r)@fit['credit'][:,i]))
        pairs.append((i,j))
    return pairs


def history(play,sim,batch,fit,v,arm,matched):
    bank = run.start(len(MODES))
    memory = []
    for e in batch:
        if matched:
            bank[1:] = bank[0]
        p = e['p'][0] if arm==0 else train.alt.exchange(e['p'][0])
        actual = slope(e)
        pairs = choices(e,bank,fit,v,memory,actual)
        a,b = np.array(pairs).T
        x = prior.rates(e,fit['early'][a],fit['late'][b])
        u,_ = play(p,e,x,bank)
        motor.check_commands(e,u)
        if matched or not memory:
            for i in range(len(MODES)):
                if pairs[0]==pairs[i]:
                    np.testing.assert_array_equal(u[0],u[i])
        n = []
        for k in (-6,0,6):
            y = sim(timing.desynchronize(p,k),u,e['setup'])
            n.append(run.fit.prev.count(y,e['deadline']))
        r = e['r']
        yield dict(seed=r['seed'],group=r['group'],offer=r['offer'],pairs=pairs,
                   predicted=float(np.mean(memory)) if memory else None,
                   latest=memory[-1] if memory else None,slope=actual,
                   hits=n[1].tolist(),floor=np.min(n,axis=0).tolist(),
                   changed=(u!=u[:1]).any(axis=(1,2)).tolist())
        if actual is not None:
            memory.append(actual)


def summary(data):
    stats = {}
    n = np.array([r['hits'] for r in data])
    for i,name in enumerate(MODES):
        v = n[:,i]
        d = v-n[:,0]
        stats[name] = dict(hits=int(v.sum()),floor=sum(r['floor'][i] for r in data),
            reached=[int(sum(v>=j)) for j in (1,2,3,4,8)],changed=sum(r['changed'][i] for r in data),
            phases=[sum(r['hits'][i] for r in data if r['offer']//2==j) for j in range(3)],
            rooms=[sum(r['hits'][i] for r in data if r['group']==j) for j in range(4)],
            gain=int(d.clip(min=0).sum()),lost=int((-d).clip(min=0).sum()),
            diff=[[r['seed'],int(k)] for k,r in zip(d,data) if k])
    return stats


def prediction(rows):
    pairs = [(r['slope'],r['predicted'],r['latest']) for r in rows
             if r['slope'] is not None and r['predicted'] is not None]
    x,y,z = np.array(pairs).T
    return dict(n=len(pairs),mae=[float(np.mean(abs(x-g))) for g in (0,y,z,-y)])


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',Path(span.__file__),Path(train.alt.__file__),*run.sources()]
    fits = span.models(files)
    v = np.array([slope(e) for h in train.histories(files,False) for e in h],float)
    assert len(v)==56
    # A missing practice mark carries no evidence of either sign.
    v = np.nan_to_num(v)
    results,stats,errors = {},{},{}
    with run.runtime() as play,law.runtime(fork) as sim:
        for kind,lookup in (('switch',old.switch),('gentle',film.histories)):
            data = list(lookup(files))
            for name in ('flex','span'):
                for arm in range(2):
                    for matched in (True,False):
                        rows = [r for h in data for r in history(play,sim,h,fits[name],v,arm,matched)]
                        key = f'{kind}-{name}-{arm}-'+('shared' if matched else 'carry')
                        assert len(rows)==24
                        results[key] = rows
                        stats[key] = summary(rows)
                        if not matched:
                            errors[kind] = prediction(rows)
                            print(key,[x['hits'] for x in stats[key].values()],flush=True)
    d = dict(velocity=v.tolist(),results=results,stats=stats,errors=errors,cpu=ref.job.cpu(),pins=src.pins(files))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(d,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
