"""Score future wrist detections, without changing the archived actions."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from .fly_motion import ROOT, digest, unit, SEEDS

GROUPS = {'extended':range(8,12),'compact':range(12,16)}


def inputs(data,method):
    h = data['history']
    v = np.diff(h,axis=1)
    velocity = h[:,-1]+v[:,-1]
    base = np.column_stack((np.ones(len(h)),v.reshape(len(v),6)/12))
    if method=='velocity':
        return velocity,np.zeros((len(h),1))
    if method=='base':
        return velocity,base
    extra = unit(np.column_stack((base[:,1:],(v[:,-1]-v[:,-2])/12))) if method=='numeric' else data[method]
    return velocity,np.hstack((base,extra))


def episode(x,residual,prior,update):
    inv,w = (v.copy() for v in prior)
    error = np.full(len(x),np.nan)
    for j,(features,y) in enumerate(zip(x,residual,strict=True)):
        pred = features@w
        if not np.isfinite(y).all():
            continue
        diff = y-pred
        error[j] = np.linalg.norm(diff)
        if update:
            response = inv@features
            gain = response/(1.+features@response)
            w += np.outer(gain,diff)
            inv -= np.outer(gain,response)
    return error[np.isfinite(error)],(inv,w)


def score(data,method,slices):
    guess,x = inputs(data,method)
    y = data['target']-guess
    empty = np.eye(x.shape[1]),np.zeros((x.shape[1],2))
    def run(i,prior,update):
        idx = slices[i]
        return episode(x[idx],y[idx],prior,update)
    learned = empty
    for i in range(6):
        _,learned = run(i,learned,True)
    def probe(state):
        return [float(run(i,state,False)[0].mean()) for i in [6,7]]
    before = probe(learned)
    output = dict(table=float(np.mean(before)),probes=before)
    for group,indices in GROUPS.items():
        output[group] = {}
        for role in ('carry','frozen','cold'):
            trials = []
            for i in indices:
                err,end = run(i,empty if role=='cold' else learned,role!='frozen')
                trials.append(dict(mean=float(err.mean()),n=len(err),first=float(err[:5].mean()),
                                   revisit=float(np.mean(probe(end)))))
            output[group][role] = {key:float(np.mean([t[key] for t in trials]))
                                   for key in ('mean','first','revisit')}
            output[group][role]['trials'] = trials
    return output


def gates(scores):
    def wins(method):
        row = scores[method]
        return all(row[g]['carry']['mean']<=.90*min(row[g]['frozen']['mean'],row[g]['cold']['mean'])
                   and row[g]['carry']['first']<row[g]['cold']['first']
                   and row[g]['carry']['revisit']<=row['table']*1.05 for g in GROUPS)
    geometry = {}
    for group in ['table',*GROUPS]:
        def value(name):
            z = scores[name][group]
            return z if group=='table' else z['carry']['mean']
        rotated = np.array([value(str(s)) for s in SEEDS])
        better = int((value('fly')<rotated).sum())
        passed = (value('fly')<=.95*min(np.median(rotated),value('base'),value('numeric'))
                  and (group=='table' or better>=4) and value('fly')<value('velocity'))
        geometry[group] = dict(median=float(np.median(rotated)),better=better,passed=bool(passed))
    return dict(wiring=all(x['passed'] for x in geometry.values()),comparison=geometry,
                adaptation={name:wins(name) for name in scores})


def report():
    cases = json.loads((ROOT/'cases.json').read_text())
    assert all(digest(Path(f))==h for f,h in cases['pins'].items())
    with np.load(ROOT/'features.npz') as src:
        data = dict(src)
    offsets = np.cumsum([0]+[len(c['ticks']) for c in cases['cases']])
    assert offsets[-1]==len(data['target'])
    spans = [slice(j,k) for j,k in zip(offsets,offsets[1:])]
    scores = {key:score(data,key,spans) for key in ('velocity','base','numeric','fly',*map(str,SEEDS))}
    return dict(scores=scores,**gates(scores),script=digest(Path(__file__)),cases=digest(ROOT/'cases.json'))


if __name__=='__main__':
    start = process_time()
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(process_time()-start,out['wiring'],out['comparison'],out['adaptation'])
    for role,r in out['scores'].items():
        print(role,round(r['table'],3),[round(r[g][k]['mean'],3) for g in GROUPS for k in ('carry','frozen','cold')])
