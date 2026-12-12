"""Timing and shoulder probes after TT1800, on the same practice arrivals."""
from itertools import product
from pathlib import Path
import sys
from time import process_time

if __name__ == '__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1800_deep_pulses as A
from .tt4_transfer_trial import _hash, _read, _write

P, R, T = A.P, A.R, A.T
ROOT = Path('artifacts/tt1801_deep_elbow')
PLAN = ROOT / 'protocol.json'
DATA = ROOT / 'effects.npz'
OPTIONS = [(0,0.,0.)] + list(product(range(4,10), [.16,.24,.32,.4,.48,.56,.64], [0.,-.24,.24]))


def design():
    ROOT.mkdir()
    pins = _read(A.PLAN)['pins']
    for f in (Path(__file__), A.PLAN, A.DATA, A.ROOT/'summary.json'):
        pins[str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    _write(PLAN, dict(pins=pins, options=OPTIONS, method='Follow up the two TT1800 '
        'rescues. At TT1702 clock minus lead (never before +6), apply simultaneous '
        'elbow and shoulder increments for four ticks. Scan 6 leads, 7 positive elbow '
        'amplitudes and three shoulder values. Verify the two previously effective '
        'pulses on every arrival. Report rescues with and without shoulder. Same nine '
        'cases, post hoc training exercise. No prospective claim.'))


def moves(x):
    z = np.zeros((len(OPTIONS),32,5))
    for i,(lead,elbow,shoulder) in enumerate(OPTIONS):
        t = max(0,T.clock(x)-lead-6)
        z[i,t:t+4,1:3] = [shoulder, elbow]
    return z


def grade(y):
    hits = y[~y[:,0]]
    options = np.array(OPTIONS)
    def coverage(selection):
        return int(hits[:,selection].any(1).sum())
    scores = y.sum(0)
    return dict(n=len(y), paid=int(scores[0]), rescue=coverage(slice(1,None)),
                elbow_only=coverage(options[:,2]==0.), combined=coverage(options[:,2]!=0.),
                best=int(scores.max()), best_options=np.where(scores==scores.max())[0].tolist(),
                overlaps=int((scores>=scores[0]+2).sum()))


def run(slot):
    assert all(_hash(Path(f)) == h for f,h in _read(PLAN)['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m, sim = P.T.motor('prior'), P.cache._env(a).engine.predict
    rows, effects = [], []
    previous = _read(A.ROOT/'summary.json')['rows']
    with np.load(A.DATA) as d:
        prior = d['legal'][:,[0,73,53]]
    check = [0, OPTIONS.index((4,.32,0.)), OPTIONS.index((7,.48,0.))]
    with P.T.course(a), P.S.C.NEAR.local.partner.enabled([]):
        for i,(item,row) in enumerate(A.deep(m)):
            assert row['prefix']==previous[i]['prefix']
            z,h,first = R.measure(a,sim,m,item,moves(item[2]['ticks'][0]['x']))
            np.testing.assert_array_equal(z['legal'][check],prior[i])
            wins = np.flatnonzero(z['legal']).tolist()
            rows.append(dict(row,wins=wins))
            effects.append(dict(servo=first['legal'],legal=z['legal'],exit=z['exit'],
                                approach=z['approach'],landing=z['landing']))
            print(row['launch'],wins[:12],len(wins),round(process_time()-start,2),flush=True)
    assert len(rows)==len(previous)
    d = {k:np.stack([e[k] for e in effects]) for k in effects[0]}
    np.savez_compressed(DATA,**d)
    rapid = np.array([r['panel']!='tt1391' for r in rows])
    report = dict(all=grade(d['legal']), rapid=grade(d['legal'][rapid]))
    _write(ROOT/'summary.json', dict(rows=rows,stats=report,cpu=process_time()-start,
                                     protocol=_hash(PLAN), data=_hash(DATA)))
    print(report)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
