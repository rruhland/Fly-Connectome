"""Count feasible alternatives on new ordinary arrivals, separate from live scores."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys
import numpy as np
from . import tt1653_stroke_audit as R
from .tt4_transfer_trial import _hash,_read,_write

L,C,D,P = R.L,R.L.C,R.L.C.D,R.L.C.P
ROOT = Path('artifacts/tt1654_rapid_options')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'
SRC = L.ROOT/'prior'


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(D.__file__),Path(L.__file__),Path(R.B.__file__),L.BANK,
             D.PLAN,SRC/'protocol.json',SRC/'fixed.json',C.ROOT/'summary.json']
    groups = []
    for i,h in enumerate(_read(SRC/'fixed.json')['files']):
        f = SRC/f'fixed-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(D.read(f)['points']):
            rows = [dict(r,bounce=b) for r,b in zip(
                [v for v in D.B.point_rows(pt,i,'tt1652') if v['leg']],R.B.offers(pt),strict=True)]
            if rows:
                groups.append(dict(panel='tt1366',f=str(f),j=j,rows=rows))
    assert sum(len(g['rows']) for g in groups)==_read(SRC/'fixed.json')['coverage']['answered']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        offsets=[0,6],groups=groups,method='Capture all ordinary TT1652 follow-ups and '
        'reissue original and all four learned movements at +6. Compare four TT1651 '
        'random offsets with same TT1630 posture. Measure availability under repeated '
        'changes. Diagnostic on original arrivals. Does not grade online games.'))


@contextmanager
def study():
    with patch.multiple(D,ROOT=ROOT,PLAN=PLAN,DATA=DATA,OFFSETS=[0,6]):
        yield


def capture(slot):
    with study():
        D.run(slot)


def load(m,offset):
    with study():
        yield from D.load(m,offset)


def stats(rows):
    def one(rr):
        y = np.array([r['legal'] for r in rr],bool).reshape(-1,9)
        faults = y[~y[:,0]]
        def grade(z):
            return [int(v.sum()) for v in (z.any(1),z[:,:4].any(1),z[:,4:].any(1))]
        return dict(n=len(rr),paid=y.sum(0).tolist(),faults=len(faults),cover=grade(faults[:,1:]))
    return dict(all=one(rows),multi=one([r for r in rows if r['bounce']['multiple']]),
        consecutive=one([r for r in rows if r['bounce']['multiple'] and r['bounce']['previous_multiple']]))


def grade(slot):
    assert not _read(ROOT/'summary.json')['errors']
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows = []
    with np.load(L.BANK) as f:
        bank = dict(f)
    cold = dict(bank,offsets=np.array(_read(C.ROOT/'summary.json')['offsets'][1:5]))
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in load(m,6):
            ticks = w['ticks'][:7]
            u = [D.tape(pt,w['t']+6)]
            for b in [bank,cold]:
                u.extend(L.gesture(ticks,m.limits,b,k) for k in range(1,5))
            z = D.score(a,sim,c,latch,np.array(u))
            assert z['legal'][0]==r['paid']
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],bounce=r['bounce'],
                legal=z['legal'].tolist(),hit=(z['approach'][:,18]>0).tolist()))
    s = stats(rows)
    _write(ROOT/'options.json',dict(rows=rows,stats=s,source=_hash(ROOT/'summary.json')))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
