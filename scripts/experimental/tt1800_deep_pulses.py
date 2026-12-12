"""Teacher-only paired joint pulses on historical deep near bounces."""
from pathlib import Path
import sys
from time import process_time

if __name__ == '__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1741_servo_practice as S
from .tt4_transfer_trial import _hash, _read, _write

R, P, T = S.R, S.P, S.T
ROOT = Path('artifacts/tt1800_deep_pulses')
PLAN = ROOT / 'protocol.json'
DATA = ROOT / 'effects.npz'
SOURCES = [S.D, T.T.H.T.H, T.T.H.T, T.T.C.S.B, T.T.Q, R.Z]
STAGES = ['prepare', 'approach', 'finish']
AMPLITUDES = [.16, .32, .48]


def design():
    ROOT.mkdir()
    files = [Path(__file__), S.PLAN, R.PLAN, R.ROOT/'summary.json']
    files.extend(Path(m.__file__) for m in (R, R.U, R.X, S, T, T.T, T.T.H))
    for module in SOURCES:
        src = module.ROOT/'summary.json'
        files.extend([Path(module.__file__), module.PLAN, module.DATA, src])
        files.extend(Path(r['f']) for r in _read(src)['rows'])
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='After counting deep outcomes, compare paired four-control positive and '
        'negative changes for each direct joint at +6, nominal impact minus seven, '
        'and nominal impact minus four. Use TT1702 onset clock and TT1740 refreshed '
        'body feedback on recorded optical packets. Verify unchanged awards and exits. '
        'Include all distinct earned shots from TT1741 sources with actual near bounce '
        'depth >=1.10, even off the fast wings. Separate TT1391 from rapid. '
        'Teacher recovery only. Actual depth is unavailable to the player.',
        stages=STAGES, amplitudes=AMPLITUDES))


def moves(x):
    clock = T.clock(x)
    starts = (6, max(6, clock-7), max(6, clock-4))
    probes = np.zeros((len(STAGES), len(AMPLITUDES), 2, 5, 32, 5))
    for p, start in enumerate(starts):
        for i, amp in enumerate(AMPLITUDES):
            for d, s in enumerate((1, -1)):
                probes[p,i,d,:,start-6:start-2,:] = (s*amp*np.eye(5))[:,None,:]
    return np.concatenate([np.zeros((1,32,5)), probes.reshape(-1,32,5)])


def deep(m):
    seen = set()
    for item in S.items(m):
        r, pt, w, c, latch = item
        k = r['leg']
        d = pt['placements']['delivered'][k]
        depth = -d['near_bounce']['ball'][1]
        if depth < 1.10:
            continue
        assert r['prefix'] not in seen
        seen.add(r['prefix'])
        yield item, dict(panel=r['panel'], prefix=r['prefix'], launch=r['launch'], leg=k,
                         depth=depth, clock=T.clock(w['ticks'][0]['x']),
                         observed=d['near_contact']['step']-w['t']-1)


def stats(y):
    misses = ~y[:,0]
    wins = y[misses,1:].reshape(-1,3,3,2,5)
    return dict(n=len(y), paid=int(y[:,0].sum()), cover=int(y[misses].any(1).sum()),
                stage=wins.any((2,3,4)).sum(0).tolist(), amplitude=wins.any((1,3,4)).sum(0).tolist(),
                signed_joint=wins.any((1,2)).sum(0).tolist(), best=int(y.sum(0).max()))


def run(slot):
    assert all(_hash(Path(f)) == h for f,h in _read(PLAN)['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m, sim = P.T.motor('prior'), P.cache._env(a).engine.predict
    rows, effects = [], []
    with P.T.course(a), P.S.C.NEAR.local.partner.enabled([]):
        for item, row in deep(m):
            r, pt, w, c, latch = item
            z, h, first = R.measure(a, sim, m, item, moves(w['ticks'][0]['x']))
            check = R.check(pt, r['leg'], z, h, 0)
            assert max(check['joints'],check['exit']) < 1.e-7 and check['paid']==check['expected']
            rows.append(dict(row, check=check, wins=np.flatnonzero(z['legal']).tolist()))
            effects.append(dict(servo=first['legal'], legal=z['legal'], exit=z['exit'],
                                approach=z['approach'], landing=z['landing']))
            print(row['launch'], rows[-1]['wins'], round(process_time()-start,2), flush=True)
    d = {k:np.stack([e[k] for e in effects]) for k in effects[0]}
    np.savez_compressed(DATA, **d)
    rapid = np.array([r['panel']!='tt1391' for r in rows])
    report = dict(all=stats(d['legal']), rapid=stats(d['legal'][rapid]))
    _write(ROOT/'summary.json', dict(rows=rows, stats=report, cpu=process_time()-start,
                                     protocol=_hash(PLAN), data=_hash(DATA)))
    print(report)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
