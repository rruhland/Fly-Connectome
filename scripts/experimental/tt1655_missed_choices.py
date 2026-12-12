"""Separate missing options, bad rankings and vetoes on unchanged live histories."""
from pathlib import Path
import numpy as np
from . import tt1654_rapid_options as Q
from .tt4_transfer_trial import _hash,_read,_write

R,L,C = Q.R,Q.L,Q.C
ROOT = Path('artifacts/tt1655_missed_choices')


def classify(y,value,action):
    if y[0]:
        return 'prior_win'
    if not any(y):
        return 'uncovered'
    best = int(np.argmax(value[1:]))+1
    if y[action]:
        return 'saved'
    if not y[best]:
        return 'ranking'
    if value[0]>=.5:
        return 'incumbent'
    return 'margin'


def report():
    files = [Q.ROOT/'options.json',Q.ROOT/'summary.json',R.ROOT/'summary.json',L.BANK,
             C.ROOT/'summary.json',Path(C.V.__file__),Path(__file__)]
    options = _read(files[0])['rows']
    prior = _read(files[1])['rows']
    visits = _read(files[2])['summary']['online']['visits']
    history = _read(files[4])['rows'][:97]
    with np.load(L.BANK) as d:
        m = C.V.Values(d['x'],d['y'],'online')
        center = d['center']
    rows = []
    for r,v,o in zip(prior,visits,options,strict=True):
        assert r['prefix']==o['prefix'] and (r['launch'],r['leg'])==(v['launch'],v['k'])
        f = L.ROOT/'online'/f"fixed-{v['i']:02}.json.gz"
        files.append(f)
        pt = Q.D.read(f)['points'][v['j']]
        w = pt['windows'][v['k']]
        original = Q.D.read(Path(r['f']))['points'][r['point']]
        assert w['ticks'][:7]==original['windows'][r['leg']]['ticks'][:7]
        assert pt['actions'][:w['t']+6]==original['actions'][:w['t']+6]
        q = C.E.A.key(w['ticks'][:7],center)[1]
        a = m.choose(q)
        y = o['legal'][:5]
        assert a==v['action'] and y[a]==v['legal']
        value = m.predict(q)
        near = {}
        for j in np.argsort(np.linalg.norm(m.x-q,axis=1)):
            t = history[j]
            if not t['legal'][0]:
                near.setdefault(t['launch'],t['legal'][6:])
            if len(near)==6:
                break
        rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],legal=y,
            predicted=value.tolist(),pick=a,best=int(np.argmax(value[1:]))+1,
            category=classify(y,value,a),near=list(near),evidence=np.sum(list(near.values()),0).tolist()))
        m.feedback(q,a,v['legal'])
    counts = {s:sum(r['category']==s for r in rows) for s in
              ('prior_win','uncovered','saved','ranking','incumbent','margin')}
    return dict(rows=rows,counts=counts,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['counts'])
    for r in s['rows']:
        if r['category'] not in ('prior_win','uncovered'):
            print(r['launch'],r['category'],r['legal'],np.round(r['predicted'],2),r['evidence'])
