"""Audit repeated changes, direct practice transfer and online decisions."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2045_lift_audit as J, tt2054_live_policy as F
from .tt4_transfer_trial import _read,_write

A = J.A
ROOT = Path('artifacts/tt2055_policy_audit')


class Check(J.Check):
    def choose(self,q,records=None):
        k,v = super().choose(q,records)
        return {'initial':2,'direct':1}.get(self.mode,k),v


def report():
    with F.study(),patch.object(J.R,'BANK',F.BANK),patch.object(A,'Check',Check):
        s = A.report()
    paths = [Path(m.__file__) for m in (F,J,A,A.A.V,A.A.G.M)]+[Path(__file__)]
    games = {}
    for mode,d in s['summary'].items():
        files = sorted((F.ROOT/mode).glob('fixed-??.json.gz'))
        assert len(files)==12
        paths.extend(files+[F.ROOT/mode/'replay/fixed.json',F.ROOT/mode/'fixed.json'])
        games[mode] = list(map(_read,files))
        rows = []
        for g in games[mode]:
            for p in g['points']:
                line = list(A.A.G.M.offers(p))[1:]
                for b,w,m in zip(A.A.G.offers(p),p['windows'][1:],line,strict=True):
                    x,z = A.A.V.flight(w['ticks'][0]['x'])[:2]
                    rows.append(dict(b,low=z<1.,wide=abs(x)>.2,seconds=m['dt'],fallback=m['fallback']))
        for b,v in zip(rows,d['visits'],strict=True):
            assert b['paid']==v['legal']
            b.update(kind=v['kind'],rise=bool(v['action']))
        d['interval'] = A.A.G.M.quant([r['seconds'] for r in rows])
        d['by_type'] = {name:A.A.grade([r for r in rows if fn(r)]) for name,fn in [
            ('low',lambda r:r['low']),('wide',lambda r:r['wide']),('rise',lambda r:r['rise']),
            ('deep',lambda r:r['v']['depth']>=1.1),('fallback',lambda r:(r['fallback'] or 0)>0),
            ('unknown',lambda r:r['fallback'] is None),('repeated',lambda r:r['multiple'] and r['previous_multiple'])]}
    d = A.J.differences(games['direct'],games['initial'])
    net = sum(r['net'] for r in d)
    a,b = (s['summary'][k]['stats'] for k in ('direct','initial'))
    s['practice'] = dict(matches=d,net=net,passed=net>=3 and a['median']>=b['median'] and a['total']>b['total'])
    s['pins'].update(J.L.W.T.G.B.A.pins(paths))
    return s


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print('online',s['passed'],s['net'],'practice',s['practice']['passed'],s['practice']['net'])
    for k,d in s['summary'].items():
        print(k,d['stats'],d['by_type'],d['rate'],d['changed'])
