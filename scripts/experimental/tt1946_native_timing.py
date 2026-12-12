"""Replay successful lessons in the complete arena using the recorded prefix."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1945_timing_transfer as T, tt1785_depth_native as V
from .tt4_transfer_trial import _hash,_read,_write

P = T.P
ROOT = Path('artifacts/tt1946_native_timing')


def lessons():
    rows = []
    for i in range(2):
        s = _read(T.ROOT/f'part-{i}.json')
        assert s['protocol']==_hash(T.PLAN)
        rows.extend(s['rows'])
    assert len(rows)==len({r['prefix'] for r in rows})==11
    return rows


def stats(rows):
    def grade(k):
        return dict(first=sum(r[k]['first']==1 for r in rows),
                    batch=sum((r[k]['first'] or 121)<=24 for r in rows),
                    legal=sum(r[k]['paid'] for r in rows),
                    stable=sum(r[k]['paid'] and r[k]['stable']>=12 for r in rows))
    return {k:grade(k) for k in T.ROLES}


def run(slot):
    slot = int(slot)
    rows = lessons()
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,coef = P.T.motor('prior'),T.B.H.C.S.R.Arm().coef
    trials = [(r,k) for r in rows for k in T.ROLES if r[k]['paid']]
    out = []
    with P.T.course(a),T.H.D.PANELS['tt1366'].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        cases = {r['prefix']:(pt,w) for r,pt,w,_,_ in T.C.load(m,0)}
        for r,k in trials[slot::4]:
            pt,w = cases[r['prefix']]
            off = 6 if k=='late' else 0
            u, = T.motion(w['ticks'][0]['x'],w['ticks'][off]['ref'],m.limits,coef,r[k]['chosen'],off)
            if off:
                start = w['t']
                u = np.vstack([np.array(pt['actions'][start:start+off])[:,:5],u])
            result = V.verify(a,pt,w,r['leg'],u,r[k]['exit'])
            print(k,r['launch'],result['exit_error'],flush=True)
            out.append(dict(prefix=r['prefix'],mode=k,**result))
    _write(ROOT/f'part-{slot}.json',out)


def report():
    rows = lessons()
    files = [Path(m.__file__) for m in (T,V,V.W)]+[Path(__file__),T.PLAN,T.C.DATA]
    files.extend(T.ROOT/f'part-{i}.json' for i in range(2))
    parts = [ROOT/f'part-{i}.json' for i in range(4)]
    out = [r for f in parts for r in _read(f)]
    assert sorted((r['prefix'],r['mode']) for r in out)==sorted(
        (r['prefix'],k) for r in rows for k in T.ROLES if r[k]['paid'])
    s = stats(rows)
    return dict(pins=T.G.B.A.pins(files+parts),verified=len(out),max_error=max(r['exit_error'] for r in out),
           all=s,gaps=stats([r for r in rows if r['gap']]),
           sample_advantage=s['warm']['batch']>=s['cold']['batch']+2,
           timing_advantage=s['warm']['legal']>=s['late']['legal']+2)


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(sys.argv[2])
    else:
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['all'],s['gaps'],s['verified'],s['max_error'])
