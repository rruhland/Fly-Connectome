"""Identify the independent recoveries and replay the first successful lesson."""
from pathlib import Path
from math import comb
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1947_lesson_reuse as L
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1948_reuse_witness')
P,V = L.P,L.W.V


def picks():
    s = _read(L.ROOT/'summary.json')
    assert s['data']==_hash(L.DATA)
    with np.load(L.DATA) as d:
        y,k = d['y'],d['expanded']
        choices = []
        for i in np.flatnonzero(~y[:,0]):
            hits = np.flatnonzero(y[i,k[i,:5]])
            if len(hits):
                j = int(k[i,hits[0]])
                choices.append(dict(**s['rows'][i],action=j,attempt=int(hits[0])+1,
                    source=s['sources'][j-1]['launch'],old=bool(y[i,1:6].any())))
        pool = y[~y[:,0],1:14].sum(1)
        random = {str(n):sum(1.-comb(13-int(h),n)/comb(13,n) for h in pool) for n in (1,5)}
    return choices,random


def run(slot):
    slot = int(slot)
    choices,_ = picks()
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,coef = P.T.motor('prior'),L.H.B.H.C.S.R.Arm().coef
    sim = P.cache._env(a).engine.predict
    with np.load(L.DATA) as d:
        z = d['z']
    results = []
    with P.T.course(a),L.H.D.PANELS['tt1366'].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        cases = {r['prefix']:(pt,w,c,l) for src in (L.H.C.Z,L.H.C)
                 for r,pt,w,c,l in src.load(m,0)}
        for r in choices[slot::4]:
            pt,w,c,l = cases[r['prefix']]
            t = w['ticks'][0]
            u = L.H.B.motion(t['x'],t['ref'],m.limits,coef,z[r['action']-1])
            actual = L.H.D.score(a,sim,c,l,u)
            assert actual['legal'][0]
            v = V.verify(a,pt,w,r['leg'],u[0],actual['exit'][0,2:5])
            assert r['launch']==v['launch']
            print(r['launch'],r['attempt'],v['exit_error'],flush=True)
            results.append(dict(**r,receipt=v))
    _write(ROOT/f'part-{slot}.json',results)


def report():
    choices,random = picks()
    parts = [ROOT/f'part-{i}.json' for i in range(4)]
    rows = [r for f in parts for r in _read(f)]
    assert sorted(choices,key=lambda r:r['prefix'])==sorted(
        [{k:v for k,v in r.items() if k!='receipt'} for r in rows],key=lambda r:r['prefix'])
    paths = parts+[Path(__file__),Path(V.__file__),Path(L.__file__),L.PLAN,L.DATA,L.ROOT/'summary.json']
    return dict(pins=L.T.G.B.A.pins(paths),verified=len(rows),first=sum(r['attempt']==1 for r in rows),
                novel=sum(not r['old'] for r in rows),random_order=random,
                max_error=max(r['receipt']['exit_error'] for r in rows))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(sys.argv[2])
    else:
        _write(ROOT/'summary.json',report())
