"""Separate the choice of high stroke from release timing on late bounces."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1780_depth_cuts as C, tt1781_depth_cue as Q
from . import tt766_continuous_drive as V
from .tt4_transfer_trial import _read, _write, _hash

R = C.L.R
P,S = R.P,C.L.E.S
Y = P.T.Y
ROOT = Path('artifacts/tt1782_route_depth')
PLAN = ROOT/'protocol.json'
MODES = ['prior','ordinary','high','earlier','later','rise']
clock = V.remaining


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(V.__file__),Path(Y.__file__),Path(Y.F.Z.__file__)]
    for m in (R,C,Q,S):
        files += [Path(m.__file__),m.PLAN,m.ROOT/'summary.json']
    files += [C.DATA]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        modes=MODES,method='Among TT1741 and TT1780 arrivals selected at onset by '
        'the TT1781 raw depth cue, test forcing the high branch off vs on from '
        'control 6. With high on, also finish two controls earlier or later by '
        'predicted time, or wait for visible rise before allowing ordinary release. '
        'Keep earlier movements, restore servo and finish, recheck precontact '
        'encoder and original exit. Retain only recorded optical inputs from historical '
        'games. Compare all options on same arrivals including false alarms. '
        'No live claim.',gate='Require two net saves without lost wins for a '
        'single choice to warrant further study.'))


def replay(m,mem,w,tape,h,mode):
    def remaining(x):
        if mode=='rise' and x[5]<0:
            return 100.
        return clock(x)+dict(earlier=-2,later=2).get(mode,0)
    if mode=='prior':
        return R.X.raw(m,mem,w,tape,mode,h)
    with patch.object(Y.F.Z,'aperture',lambda _:0 if mode=='ordinary' else 2.), \
         patch.object(V,'remaining',remaining):
        return R.X.raw(m,mem,w,tape,'prior',h)


def items(m):
    yield from S.items(m)
    yield from C.load(m,6)


def run(slot):
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in items(m):
            d = Q.cue(w['ticks'][0]['x'])
            if d is None or d[0]<Q.DEEP:
                continue
            k = r['leg']
            mem,tape,base = R.setup(m,r,pt,w)
            changes = np.zeros((len(MODES),32,5))
            _,h = R.trial(a,sim,m,c,latch,[base],changes[:1])
            for _ in range(4):
                raw = [replay(m,mem,w,tape,b,mode) for b,mode in zip(
                    np.broadcast_to(h,(len(MODES),32,17)),MODES,strict=True)]
                z,h = R.trial(a,sim,m,c,latch,raw,changes)
            assert z['legal'][0]==r['paid']
            check = R.check(pt,k,z,h,0) if r['touched'] else None
            if check:
                assert max(check['joints'],check['exit'])<1.e-7
            for i,mode in enumerate(MODES):
                x,n = replay(m,mem,w,tape,h[i],mode)
                assert n==raw[i][1]
                np.testing.assert_allclose(x,raw[i][0],atol=1.e-9)
            e = pt['credit'][k]['eligibility'] or {}
            rows.append(dict(launch=r['launch'],prefix=r['prefix'],panel=r['panel'],leg=k,
                estimate=d[0],depth=-pt['placements']['delivered'][k]['near_bounce']['ball'][1],
                early=e.get('early'),release=e.get('release'),check=check,
                legal=z['legal'].tolist(),length=[n for x,n in raw]))
            print(r['launch'],rows[-1]['legal'],rows[-1]['length'],flush=True)
    assert len(rows)==len(set(r['prefix'] for r in rows))
    stats = S.stats(np.array([r['legal'] for r in rows]))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats))
    print(stats)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
