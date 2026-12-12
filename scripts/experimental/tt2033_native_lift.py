"""Full native award reissue for each successful TT2032 movement."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2032_rising_stroke as T
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2033_native_lift')
V,P,W = T.W.L.W.V,T.P,T.W


def choices():
    s = T.report()
    assert s==_read(T.ROOT/'summary.json')
    return [(r,k) for r in s['rows'] for k in T.ROLES if r[k]['paid']]


def run(slot):
    slot = int(slot)
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,coef = P.T.motor('prior'),W.V.R.Arm().coef
    d = T.L.load()
    rows = []
    with P.T.course(a),T.D.PANELS['tt1366'].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        data = T.cases(m)
        for r,k in choices()[slot::4]:
            i = r['i']
            b,pt,w,_,_ = data[i]
            t = w['ticks'][0]
            assert r['prefix']==b['prefix']
            v = r[k]
            if k=='ordinary':
                u, = T.C.F.B.motion(t['x'],t['ref'],m.limits,coef,v['z'])
            else:
                j = 2 if k=='lob' else 0
                u, = T.motion(t['ref'],m.limits,d['q'][i,j,0],d['ticks'][i,j,0],v['z'])
            proof = V.verify(a,pt,w,r['leg'],u,v['exit'])
            impact = next(e for e in a.events[proof['matched_events']:] if e['kind']=='contact'
                          and e.get('side')==1)
            sep = next(e for e in a.events[proof['matched_events']:] if e.get('collider')=='learner_racket')
            flight = proof['award']['time']-sep['time']
            rows.append(dict(i=i,mode=k,flight=flight,impact=impact,**proof))
            print(i,k,round(flight,3),proof['exit_error'],flush=True)
    _write(ROOT/f'part-{slot}.json',rows)


def report():
    paths = [ROOT/f'part-{i}.json' for i in range(4)]
    rows = [r for f in paths for r in _read(f)]
    assert sorted((r['i'],r['mode']) for r in rows)==sorted((r['i'],k) for r,k in choices())
    paths += [Path(__file__),Path(V.__file__),Path(V.W.__file__),T.PLAN,T.ROOT/'summary.json',T.L.PLAN]
    return dict(pins=W.T.G.B.A.pins(paths),verified=len(rows),unique=len({r['i'] for r in rows}),
        max_error=max(r['exit_error'] for r in rows),flights={k:[r['flight'] for r in rows
                   if r['mode']==k] for k in T.ROLES})


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        print(s['verified'],s['unique'],s['max_error'])
        _write(ROOT/'summary.json',s)
    else:
        run(sys.argv[1])
