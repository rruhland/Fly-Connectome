"""Check actual changes in pace and rise, including fallback depth choices."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2220_flat_depth as Z
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2221_flat_audit')
A = Z.H.A


def report():
    with patch.object(A,'R',Z):
        s = A.report()
    paths = [Path(__file__),Path(Z.__file__),Z.H.ROOT/'summary.json']
    by = {(r['launch'],r['leg']):r for r in s['rows']}
    assert len(by)==len(s['rows'])
    trials = []
    for f in sorted((Z.ROOT/'online').glob('fixed-??.json.gz')):
        for p in _read(f)['points']:
            for req in p['placements']['requested'][1:len(p['placements']['delivered'])]:
                if 'flat' not in req:
                    continue
                d = req['flat']
                k = req['leg']
                r = by[p['card']['id'],k]
                assert r['family']=='depth' and d['prior']>=2.92
                assert Z.V.previous(p['events'],req['time_s'])==d['prior']
                assert 64>=d['verified']>=d['qualified']>=d['deep']>=d['large']
                if r['forecast'] is not None:
                    assert d['deep'] and r['proof'] and r['v']['depth']>=1.1
                    assert r['target']==d['goal'] and r['proof']['bounce_error']<.001
                trials.append(dict(launch=r['launch'],leg=k,fallback=r['forecast'] is None,
                    actual=r['v']['rise'],depth=r['v']['depth'],change=r['change']['rise'],**d))
    s['pins'].update(Z.F.W.T.G.B.A.pins(paths))
    s['flat'] = trials
    s['flat_totals'] = {k:sum(r[k] for r in trials) for k in
                        ('verified','qualified','deep','large','fallback')}
    return s


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['summary']['stats'],s['summary']['rate'],s['flat_totals'],s['large'],s['passed'])
