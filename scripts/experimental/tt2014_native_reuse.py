"""Issue the newly available and newly selected saves through real awards."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2013_cross_practice as C, tt2011_timing_credit as J
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2014_native_reuse')
W,P,H,D,V = C.W,C.P,C.H,C.D,C.W.L.W.V


def choices():
    rows,x,y,new,source = C.load()
    result = _read(C.ROOT/'summary.json')['results']
    old,after = (result[k]['online']['actions'] for k in ('original','expanded'))
    full = np.hstack([y,new])
    cases = []
    for i,(a,b) in enumerate(zip(old,after,strict=True),W.N):
        if not y[i].any() and new[i].any():
            k = b if full[i,b] else int(np.flatnonzero(full[i])[0])
            cases.append((i,k,'new'))
        elif not full[i,a] and full[i,b]:
            cases.append((i,b,'selected'))
    _,_,_,_,_,pair,keep = J.load()
    for i in range(W.N,len(y)):
        if keep[i] and pair[i,1].any() and not y[i].any():
            cases.append((i,int(np.flatnonzero(pair[i,1])[0]),'delayed'))
    return cases


def run(slot):
    slot = int(slot)
    cases = choices()
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    with np.load(H.L.BANK) as bank:
        z,coef = bank['z'],bank['coef']
    expanded = np.vstack([z,[r['chosen'] for r in _read(C.PLAN)['choices']]])
    records = []
    with P.T.course(a),D.PANELS['tt1366'].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        items = [v for group in W.GROUPS[3:] for v in group.load(m,0)]+list(H.load(m,'prior',0))
        for i,k,mode in cases[slot::4]:
            r,pt,w,c,latch = items[i-W.N]
            t = w['ticks'][0]
            off = C.E.offset(w) if mode=='delayed' else 0
            x = w['pre'][off]['x'] if off else t['x']
            u = W.T.motion(x,t['ref'],m.limits,coef,expanded[k-1],-off)
            s = D.score(a,sim,c,latch,u)
            assert s['legal'][0]
            receipt = V.verify(a,pt,w,r['leg'],u[0],s['exit'][0,2:5])
            records.append(dict(i=i,k=k,mode=mode,prefix=r['prefix'],**receipt))
            print(i,k,mode,r['launch'],receipt['exit_error'],flush=True)
    _write(ROOT/f'part-{slot}.json',records)


def report():
    paths = [ROOT/f'part-{i}.json' for i in range(4)]
    records = [r for f in paths for r in _read(f)]
    assert sorted(choices())==sorted((r['i'],r['k'],r['mode']) for r in records)
    paths += [Path(m.__file__) for m in (C,J,V,V.W)]+[Path(__file__),C.ROOT/'summary.json',
              J.ROOT/'summary.json',C.PLAN]
    return dict(pins=W.T.G.B.A.pins(paths),verified=len(records),unique=len({r['prefix'] for r in records}),
                error=max(r['exit_error'] for r in records))


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        print(s['verified'],s['unique'],s['error'])
        _write(ROOT/'summary.json',s)
    else:
        run(sys.argv[1])
