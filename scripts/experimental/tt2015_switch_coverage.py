"""Separate missing actions and selection errors by actual successive bounce change."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2013_cross_practice as C, tt2011_timing_credit as J
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2015_switch_coverage')
G,W = C.H.J.A.G,C.W


def report():
    rows,_,y,new,_ = C.load()
    _,_,_,_,orig,pair,keep = J.load()
    np.testing.assert_array_equal(y,orig)
    full = np.hstack([y,new])
    s = C.report()
    cand = s['results']
    files = [Path(__file__),Path(G.__file__),Path(G.M.__file__),Path(W.V.__file__),
             C.ROOT/'summary.json',J.ROOT/'summary.json']
    records = []
    source = [g.ROOT/'summary.json' for g in W.GROUPS[3:]]+[C.H.ROOT/'prior/summary.json']
    for path in source:
        files.append(path)
        for r in _read(path)['rows']:
            j = len(records)
            i = j+W.N
            assert rows[i]['prefix']==r['prefix']
            f = Path(r['f'])
            files.append(f)
            pt = C.D.read(f)['points'][r['point']]
            k = r['leg']
            rec = list(G.offers(pt))[k-1]
            bounce = list(G.M.offers(pt))[k]
            assert rec['paid']==y[i,0]
            a,b = (cand[g]['online']['actions'][j] for g in ('original','expanded'))
            z = W.V.flight(r['onset'])
            records.append(dict(rec,i=i,launch=r['launch'],leg=k,projected=z.tolist(),
                fallback=bounce['fallback'],seconds=bounce['dt'],old=a,expanded=b,
                outcomes=[bool(v) for v in (y[i,0],y[i,a],full[i,b],y[i].any(),full[i].any(),
                    full[i].any() or (keep[i] and pair[i].any()))]))
    assert len(records)==87
    def grade(test):
        t = [r['outcomes'] for r in records if test(r)]
        return [len(t)]+np.asarray(t,dtype=int).reshape(-1,6).sum(0).tolist()
    stats = dict(all=grade(lambda r:True),low=grade(lambda r:r['projected'][1]<1.),
        deep=grade(lambda r:r['v']['depth']>=1.1),multi=grade(lambda r:r['multiple']),
        repeated=grade(lambda r:r['multiple'] and r['previous_multiple']),
        zero=grade(lambda r:all(r['change'][k]<v for k,v in G.SCALES.items())),
        fast=grade(lambda r:r['v']['pace']>4.),fallback=grade(lambda r:(r['fallback'] or 0)>0),
        unknown=grade(lambda r:r['fallback'] is None),
        **{k:grade(lambda r:r['change'][k]>=v) for k,v in G.SCALES.items()})
    return dict(pins=W.T.G.B.A.pins(files),stats=stats,received=G.stats(records),
        columns=['arrivals','ordinary','old','expanded','old_possible','expanded_possible',
                 'including_other_timing'],rows=records)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['received']['ranges'])
