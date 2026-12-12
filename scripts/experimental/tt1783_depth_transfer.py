"""Transfer a paired shoulder and elbow change to the later four deep balls."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1782_route_depth as H, tt1801_deep_elbow as E
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1783_depth_transfer')
PLAN = ROOT/'protocol.json'
R,P,Q,C = H.R,H.P,H.Q,H.C


def design():
    ROOT.mkdir()
    files = [Path(__file__)]
    for m in (R,E,C,Q):
        files += [Path(m.__file__),m.PLAN,m.ROOT/'summary.json']
    files += [E.DATA,C.DATA]
    best, = _read(E.ROOT/'summary.json')['stats']['rapid']['best_options']
    assert best==47
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        best=best,method='Use onset TT1781 raw cue to enable TT1801 training winner '
        'on all TT1745 original earned approaches. Compete with no edit and two '
        'single-axis controls. Also measure all 126 training moves as a teacher '
        'coverage check. Replay with renewed body feedback. This is historical '
        'transfer after seeing TT1745 failures and depth cues, no fresh claim.',
        gate='Retain for wider practice on two or more saved losses with no '
        'displaced win. Otherwise retire the single shared movement.'))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    avoid = _read(E.ROOT/'summary.json')['rows']
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for item in C.load(m,6):
            r,pt,w,c,latch = item
            assert all(r['launch']!=k['launch'] and r['prefix']!=k['prefix'] for k in avoid)
            k = r['leg']
            x = w['ticks'][0]['x']
            d = Q.cue(x)
            if d is None or d[0]<Q.DEEP:
                continue
            u = E.moves(x)
            shoulder,elbow = u[p['best']].copy(),u[p['best']].copy()
            shoulder[:,2] = 0
            elbow[:,1] = 0
            z,h,_ = R.measure(a,sim,m,item,np.stack([*u,shoulder,elbow]))
            check = R.check(pt,k,z,h,0) if r['touched'] else None
            if check:
                assert max(check['joints'],check['exit'])<1.e-7
            rows.append(dict(launch=r['launch'],leg=k,prefix=r['prefix'],check=check,
                matched=z['legal'][[0,p['best'],-2,-1]].tolist(),
                exits=z['exit'][[0,p['best'],-2,-1],2:5].tolist(),
                wins=np.flatnonzero(z['legal'][:-2]).tolist()))
            print(rows[-1]['launch'],rows[-1]['matched'],rows[-1]['wins'],flush=True)
    assert len(rows)==4
    y = np.array([r['matched'] for r in rows])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=H.S.stats(y)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
