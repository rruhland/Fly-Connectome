"""Verify TT2140 commits and count which vertical changes survive timed reach."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2140_rebound_search as R
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2141_rebound_audit')
A = R.A.R.A


def report():
    with patch.object(A,'V',R):
        s = A.report()
    records,files = [],[Path(__file__),Path(A.__file__),Path(R.__file__)]
    it = iter(s['rows'])
    for f in sorted((R.ROOT/'online').glob('fixed-??.json.gz')):
        files.append(f)
        for p in _read(f)['points']:
            R.check_game(dict(points=[p]))
            for k,r in enumerate(p['placements']['requested'][1:len(p['placements']['delivered'])],1):
                row = next(it)
                assert row['launch']==p['card']['id'] and row['leg']==k
                if 'rebound' not in r:
                    continue
                d = r['rebound']
                assert d['possible']>=d['verified']>=d['impact']>=d['bounce']>=d['qualified']
                assert d['bounce']>=d['available']>=d['reachable'] and d['reachable']<=d['qualified']
                if row['forecast'] is not None:
                    assert row['proof'] and d['qualified']>0 and row['proof']['bounce_error']<.001
                records.append(dict(launch=row['launch'],leg=k,actual=row['v']['rise'],
                    switched=row['change']['rise']>=1,fallback=row['forecast'] is None,**d))
    assert next(it,None) is None
    s['pins'].update(R.F.W.T.G.B.A.pins(files))
    s['candidates'] = records
    s['total'] = {k:sum(r[k] for r in records) for k in ('verified','impact','bounce','qualified',
                                                         'available','reachable','switched','fallback')}
    s['opportunities'] = {k:sum(r[k]>0 for r in records) for k in ('available','reachable')}
    s['large'] = [dict(launch=r['launch'],leg=r['leg'],paid=r['paid'],change=r['change']['rise'])
                  for r in s['rows'] if r['change']['rise']>=1]
    return s


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['summary']['stats'],s['summary']['rate'],s['total'],s['opportunities'],s['passed'])
    print(s['bounce'],s['by_type'])
