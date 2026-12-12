"""Reissue public estimated lifts through the first award after the intervention."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2036_lift_transfer as H, tt2033_native_lift as A
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2037_public_awards')
B,V,W,P = H.B,A.V,H.W,H.P


def cases():
    rows,x,old,new,bank = H.load()
    s = H.report()
    assert s==_read(H.ROOT/'summary.json')
    chosen = {}
    for v in B.report()['rows']:
        if v['i']>=W.N and v['learned']['paid']:
            chosen[(v['i'],'practice')] = dict(kind='learned',z=v['learned']['z'])
    action = s['results']['online']['actions']
    # One witness per newly covered approach, preferring the chosen movement.
    for i in set(s['groups']['all']['extra']+s['groups']['all']['rescued']):
        j = action[i-W.N]-old.shape[1]
        if j>=0 and new[i,j]:
            chosen[(i,'chosen')] = bank[j]
        elif not old[i].any():
            chosen[(i,'available')] = bank[int(np.flatnonzero(new[i])[0])]
    return sorted(chosen.items())


def run(slot):
    slot = int(slot)
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = P.T.motor('prior')
    with np.load(B.K.DATA) as d:
        fit = dict(d)
    results = []
    with P.T.course(a),B.D.PANELS['tt1366'].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        data = B.T.cases(m)
        sim = P.cache._env(a).engine.predict
        for (i,k),option in cases()[slot::4]:
            r,pt,w,c,latch = data[i-W.N]
            t = w['ticks'][0]
            u = H.command(t,m.limits,fit,option)
            z = B.D.score(a,sim,c,latch,u[None])
            assert z['legal'][0]
            v = V.verify(a,pt,w,r['leg'],u,z['exit'][0,2:5])
            results.append(dict(i=i,mode=k,lesson=option,prefix=r['prefix'],**v))
            print(i,k,r['launch'],v['exit_error'],flush=True)
    _write(ROOT/f'part-{slot}.json',results)


def report():
    paths = [ROOT/f'part-{i}.json' for i in range(4)]
    records = [v for f in paths for v in _read(f)]
    assert sorted([((v['i'],v['mode']),v['lesson']) for v in records])==cases()
    paths += [Path(__file__),Path(V.__file__),Path(H.__file__),H.PLAN,H.ROOT/'summary.json',
              B.ROOT/'summary.json',B.K.DATA]
    return dict(pins=W.T.G.B.A.pins(paths),verified=len(records),unique=len({r['i'] for r in records}),
        max_error=max(r['exit_error'] for r in records),
        counts={k:sum(v['mode']==k for v in records) for k in ('practice','chosen','available')})


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        print(s['counts'],s['max_error'])
        _write(ROOT/'summary.json',s)
    else:
        run(sys.argv[1])
