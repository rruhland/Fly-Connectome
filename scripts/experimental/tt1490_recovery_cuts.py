"""Reconstruct the last six preparation controls before every TT1451 prior reply."""
from pathlib import Path
from time import process_time
import numpy as np

from . import tt1432_long_cut as L
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1490_recovery_cuts')
DATA = ROOT/'physical.npz'
NEW = Path('artifacts/tt1451_sweep_games')
P, D = L.P, L.D


def jobs():
    for i, expected in enumerate(_read(NEW/'prior.json')['files']):
        f = NEW/f'prior-{i:02}.json.gz'
        assert _hash(f) == expected
        for j, pt in enumerate(D.read(f)['points']):
            rows = [dict(r, f=str(f), point=j) for r in D.B.point_rows(pt, i, 'tt1451') if r['leg']]
            if rows:
                yield pt, rows


def run():
    ROOT.mkdir(exist_ok=True)
    start = process_time()
    P.S.C.worker([3])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = P.T.motor('prior')
    cuts, rows = [], []
    for pt, group in jobs():
        with P.T.course(a), D.PANELS['tt1366'].enabled(a), P.S.C.NEAR.local.partner.enabled([]):
            begin = 0
            for row in group:
                w = pt['windows'][row['leg']]
                end = w['t']-6
                P.cache._replay(a, pt, begin, end, P.R.O.advance)
                begin = end
                args = D.args(w,m,-6)
                np.testing.assert_array_equal(a.joints, args[1])
                cuts.append(P.cache._Cut.capture(a,args))
                rows.append(dict(row, latch=P.V.table_contact(pt['events'],end)))
            print(len(rows),process_time()-start,flush=True)
    assert len(rows) == len(set(r['prefix'] for r in rows)) == 14
    P.V.X._npz(DATA,state=[c.state for c in cuts],received=[c.received for c in cuts])
    files = [Path(__file__), NEW/'prior.json', NEW/'protocol.json', DATA]
    files += [Path(t.__file__) for t in (D,D.B,P.cache,P.R.O,D.PANELS['tt1366'])]
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
        for f in files},rows=rows,cpu=process_time()-start))


def load(m):
    s = _read(ROOT/'summary.json')
    assert all(_hash(Path(f))==v for f,v in s['pins'].items())
    with np.load(DATA) as data:
        for r,st,flag in zip(s['rows'],data['state'],data['received'],strict=True):
            pt = D.read(Path(r['f']))['points'][r['point']]
            w = pt['windows'][r['leg']]
            yield r,pt,w,P.cache._Cut(st,flag,D.args(w,m,-6)),r['latch']


if __name__ == '__main__':
    run()
