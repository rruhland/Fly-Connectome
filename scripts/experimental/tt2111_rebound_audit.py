"""Reissue both options' recorded comparisons and grade real consecutive arrivals."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2110_rebound_options as R
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2111_rebound_audit')


def report():
    with patch.object(R.A,'V',R):
        s = R.A.report()
    options = []
    files = [Path(__file__),Path(R.A.__file__),Path(R.V.__file__)]
    for f in sorted((R.ROOT/'online').glob('fixed-??.json.gz')):
        files.append(f)
        for p in _read(f)['points']:
            for r in p['placements']['requested'][1:len(p['placements']['delivered'])]:
                v = r.get('preview') or {}
                if 'option' in v:
                    u = v['option']
                    goal = v['rise_goal']
                    a,b = u['original'],u['alternative']
                    assert (b is not None and abs(goal-b)+.04<abs(goal-a))==u['selected']
                    assert v['estimated_rise']==(b if u['selected'] else a)
                    options.append(dict(launch=p['card']['id'],leg=r['leg'],goal=goal,**u))
    s['pins'].update(R.F.W.T.G.B.A.pins(files))
    s['options'] = options
    s['applied'] = sum(v['selected'] for v in options)
    s['forecast_errors'] = [abs(r['forecast']-r['v']['rise']) for r in s['rows'] if r['forecast'] is not None]
    return s


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['summary']['stats'],s['summary']['rate'],s['bounce'],s['by_type'],s['passed'])
