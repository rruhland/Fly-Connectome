"""Reconstruct selector, actions, learning and actual returns across all trajectories."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2044_live_lift as R, tt1954_case_memory as M
from .tt4_transfer_trial import _read,_write

A,L = M.A,R.L
ROOT = Path('artifacts/tt2045_lift_audit')


class Check(A.Check):
    def __init__(self,mode='online'):
        self.mode = mode
        with np.load(R.BANK) as bank:
            self.bank = dict(bank)
        self.x = self.bank['x'][:0 if mode=='cold' else None]
        y = self.bank['y'][:len(self.x)].astype(float)
        self.base = (y.sum(0)+.5)/(len(y)+1)
        a = y-self.base
        z = np.vstack((a,np.eye(y.shape[1])*np.sqrt(2.)))
        z /= np.linalg.norm(z,axis=0)
        self.share = z.T@z
        chol = np.linalg.cholesky(self.kernel(self.x,self.x)+.35*np.eye(len(y)))
        self.factor = np.linalg.solve(chol,np.eye(len(y)))
        self.coef = self.factor.T@(self.factor@a)
        self.records = []


def report():
    with R.study(),patch.object(A,'Check',Check):
        s = A.report()
    paths = [Path(__file__),Path(R.__file__),Path(A.__file__),Path(M.__file__)]
    for mode,d in s['summary'].items():
        rows = []
        for f in sorted((R.ROOT/mode).glob('fixed-??.json.gz')):
            paths.append(f)
            for p in _read(f)['points']:
                line = list(A.A.G.M.offers(p))[1:]
                for b,w,m in zip(A.A.G.offers(p),p['windows'][1:],line,strict=True):
                    z = A.A.V.flight(w['ticks'][0]['x'])[1]
                    rows.append(dict(b,low=bool(z<1.),seconds=m['dt'],fallback=m['fallback']))
        assert len(rows)==len(d['visits'])
        for b,v in zip(rows,d['visits'],strict=True):
            assert b['paid']==v['legal']
            b.update(kind=v['kind'],rise=v['action']>26)
        d['reply_interval'] = A.A.G.M.quant([r['seconds'] for r in rows])
        d['by_type'] = {k:A.A.grade([r for r in rows if fn(r)]) for k,fn in [
            ('fallback',lambda r:(r['fallback'] or 0)>0),
            ('unknown',lambda r:r['fallback'] is None),
            ('low',lambda r:r['low']),('rise',lambda r:r['rise']),
            ('low_rise',lambda r:r['low'] and r['rise']),
            ('deep',lambda r:r['v']['depth']>=1.1),
            ('repeated',lambda r:r['multiple'] and r['previous_multiple'])]}
    check = Check()
    pivots = []
    for j,v in enumerate(s['summary']['online']['visits']):
        e = _read(R.ROOT/'online'/f"fixed-{v['i']:02}.json.gz")['points'][v['j']]['credit'][v['k']]
        q = np.asarray(e['eligibility']['estimate'])
        case = M.trace(check,q,None,check.records)
        if case:
            pivots.append(dict(index=j,launch=v['launch'],**case))
        check.records.append((q,v['action'],v['legal']))
    s['pivots'] = pivots
    s['pins'].update(L.W.T.G.B.A.pins(paths+[Path(A.A.V.__file__),Path(A.A.G.M.__file__)]))
    return s


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['net'],s['passed'])
    for k,v in s['summary'].items():
        print(k,v['stats'],v['answered'],v['interventions'],v['changed'],v['by_type'])
