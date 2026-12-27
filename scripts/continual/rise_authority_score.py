"""CL1691. Estimate intervention outcomes without using the evaluation panel."""
import json
import gzip
from pathlib import Path

import numpy as np

from . import rise_authority as exp

OUT = exp.ROOT/'results.json'
OPTIONS = exp.MENU
REVERSE = np.array([OPTIONS.index((a,t,-d)) for a,t,d in OPTIONS])
MODELS = ('global','clock','full')


def predict(practice, query, model):
    def points(events):
        return np.array([e['clock']+(e['posture'] if model=='full' else []) for e in events])
    target = np.array([e['eligible'] for e in practice],bool)
    target[:,0] = target.any(1)
    d = np.sum((points(query)[:,None]-points(practice)[None])**2,2)
    if model=='global':
        d.fill(0.)
    weights = np.exp(-.5*(d-d.min(1,keepdims=True)))
    return weights @ target / weights.sum(1,keepdims=True)


def select(p):
    j = p[:,1:].argmax(1)+1
    return np.where(p[np.arange(len(p)),j]>.5,j,0)


def median(x):
    return round(float(np.median(x)),3) if x.size else None


def summarize(rows, stage, estimates):
    e = [r['stages'][stage] for r in rows]
    def stack(k):
        return np.array([t[k] for t in e])
    eligible, h, hits, high = map(stack,['eligible','outcome','hits','high'])
    n = len(rows)
    idx = np.arange(n)
    no = np.zeros(n,int)
    end = np.array([r['deadline'] for r in rows])
    at = np.array([r['times'][stage] for r in rows])/30.
    nominal = h[:,0]
    good = (nominal[:,:,3]>0)&(nominal[:,:,3]<end[:,None])
    both = good&good[:,:1]
    gain = np.where(both,1000*(nominal[:,:,1]-nominal[:,:1,1]),-np.inf)
    first = stack('first')

    def score(j):
        valid = good[idx,j]
        outcome = nominal[idx,j][valid]*1000
        actual = hits[idx,:,j]
        y = actual[:,0]
        z = hits[:,0,0]
        return dict(chosen=(j!=0).sum(),changed=(first[idx,j]>=0).sum(),
                    immediate=(first[idx,j]==0).sum(),robust=eligible[idx,j].sum(),
                    missing=(~valid).sum(),lift=median(outcome[:,0]),rise=median(outcome[:,1]),
                    impact=median(outcome[:,3]),gain=median(gain[idx,j][both[idx,j]]),
                    first=(y>0).sum(),pairs=(y>1).sum(),hits=y.sum(),firstLost=((z>0)&(y==0)).sum(),
                    lost=np.maximum(z-y,0).sum(),added=np.maximum(y-z,0).sum(),
                    timed=actual.sum(0).tolist(),floor=actual.min(1).sum(),
                    high=high[idx,0,j].sum(),issued=stack('issued')[idx,j].sum(),
                    rapid=stack('rapid')[idx,j].sum())

    def count(where):
        return eligible[:,[i for i,op in enumerate(OPTIONS) if where(*op)]].any(1).sum()

    best = gain.max(1)[good[:,0]]
    y = eligible.any(1)
    summary = dict(n=n,available=y.sum(),base=score(no),
                   leadMS=median((nominal[:,0,3]-at)[good[:,0]]*1000),
                   maxGain=median(best),nominal3mm=(best>=3).sum(),
                   nominal50=(high[:,0]>0).any(1).sum(),
                   sameAll=(first<0).all(1).sum(),
                   sameAtCue=(first!=0).all(1).sum(),
                   axis=[count(lambda a,t,d: a==axis) for axis in exp.AXES],
                   sign=[count(lambda a,t,d: d*s>0) for s in [-1,1]],
                   duration=[count(lambda a,t,d: t==l) for l in [1,2]],
                   options=eligible.sum(0).tolist())
    for name,prob in estimates.items():
        chosen = select(prob)
        summary[name] = dict(anyError=np.mean((prob[:,0]-y)**2),
                             pulseError=np.mean((prob[:,1:]-eligible[:,1:])**2),
                             apply=score(chosen),reverse=score(REVERSE[chosen]))
    return summary


def evaluate(rows):
    report = {}
    choices = {}
    for panel in exp.film.PANELS:
        train = [r for r in rows if r['panel']!=panel and r['times']]
        test = [r for r in rows if r['panel']==panel and r['times']]
        assert not set(r['seed'] for r in train)&set(r['seed'] for r in test)
        report[panel] = {}
        choices[panel] = dict(seeds=[r['seed'] for r in test])
        for stage in exp.STAGES:
            p = {m: predict([r['stages'][stage] for r in train],
                            [r['stages'][stage] for r in test],m) for m in MODELS}
            choices[panel][stage] = {m:select(v).tolist() for m,v in p.items()}
            report[panel][stage] = {}
            weak = np.array([r['level']<.7 for r in test])
            for cohort,take in [('weak',weak),('strong',~weak),('all',weak|~weak)]:
                report[panel][stage][cohort] = summarize(
                    [r for r,b in zip(test,take) if b],stage,{m:v[take] for m,v in p.items()})
    return dict(report=report,choices=choices)


def main():
    raw = json.loads(gzip.decompress(exp.DATA.read_bytes()))
    assert raw['pins']==exp.src.pins(list(map(Path,raw['pins'])))
    assert raw['menu']==list(map(list,OPTIONS))
    data = evaluate(raw['rows'])
    data['pins'] = exp.src.pins([Path(__file__),exp.DATA])
    with OUT.open('x') as f:
        json.dump(data,f,default=int,allow_nan=False,separators=(',',':'))


if __name__=='__main__':
    main()
