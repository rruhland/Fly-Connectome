"""Recount distinct rescues versus recovery of the same cases."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2390_late_choice as T, tt2354_stroke_transfer as H
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2391_late_audit')


def load():
    p = _read(T.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert p['items']==list(T.observations())
    files = [Path(__file__),T.PLAN,H.DATA,H.ROOT/'summary.json']
    assert _hash(H.DATA)==_read(files[-1])['data']
    y = np.empty((20,3,330,3),bool)
    for j in range(3):
        f = T.ROOT/f'part-{j}.npz'
        files.extend([f,f.with_suffix('.json')])
        assert _read(files[-1])==dict(plan=_hash(T.PLAN),data=_hash(f))
        with np.load(f) as d:
            np.testing.assert_array_equal(d['i'],np.arange(j,20,3))
            y[d['i']] = d['y']
    with np.load(H.DATA) as held,np.load(T.C.BANK) as b:
        np.testing.assert_array_equal(held['prefix'][:20],[r['prefix'] for r in p['items']])
        selected = np.r_[0,1+b['chosen'],1+b['top']]
        ref = np.r_[0,6:12]
        np.testing.assert_array_equal(y[:,0,selected,0],held['paid'][:20,ref])
        np.testing.assert_array_equal(y[:,0,selected,1:],held['shifts'][:20,ref])
    assert (y[:,:,0]==y[:,0:1,0]).all()
    return y,p['items'],files


def stats(y):
    base = y[:,0,0]
    covered = y.any(2)
    def ids(a):
        return np.flatnonzero(a).tolist()
    modes = {}
    for j,k in enumerate(('onset','upward','next')):
        selected = covered[:,j]
        modes[k] = dict(covered=ids(selected),rescues=ids(selected&~base),
            retained=ids(selected&covered[:,0]&~base),new=ids(selected&~covered[:,0]),
            lost=ids(~selected&covered[:,0]))
    return dict(base=ids(base),**modes)


def report():
    y,items,files = load()
    nominal,paired = stats(y[:,:,:,0]),stats(y.all(3))
    required = len(nominal['onset']['rescues'])
    keep = len(nominal['upward']['retained'])
    rows = [dict(**r,paid=a[:,:,0].sum(1).tolist(),paired=a.all(2).sum(1).tolist())
            for r,a in zip(items,y,strict=True)]
    return dict(pins=T.S.W.T.G.B.A.pins(files),rows=rows,nominal=nominal,paired=paired,
                passed=4*keep>=3*required and len(paired['upward']['rescues'])>=4)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['nominal'],s['paired'],s['passed'])
