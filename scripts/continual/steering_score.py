"""CL080. Assess recovery among opportunities lost by borrowing all angles."""
from pathlib import Path
import numpy as np
from .steering import w,ROLES,DATA,ROOT,_read,_write,digest


def rates(y):
    lost = y[:,1]&~y[:,2]
    return dict(count=y.sum(0).tolist(),lost=int(lost.sum()),
                retained=y[y[:,1]].sum(0).tolist(),regained=y[lost].sum(0).tolist())


def decision(r):
    def accept(k):
        return bool(r['lost']>=8 and r['retained'][k]*4>=3*r['count'][1] and
                    r['regained'][k]*2>=r['lost'])
    pair = r['count'][3]>=max(r['count'][5:])+3
    return dict(steer=accept(3) and pair,bend=accept(4),beats_singles=pair)


def report():
    meta = _read(ROOT/'checks.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(DATA) as f:
        d = dict(f)
    ids = d['index']
    v = d['values']
    assert len(np.unique(ids))==len(ids)==56 and ids.min()>=61 and d['donor'].max()<61
    launch = np.array([r['launch'] for r in _read(w.base.ROOT/'cases.json')['rows']])
    assert set(launch[ids]).isdisjoint(launch[d['donor']])
    np.testing.assert_array_equal(v[:,0,:5],v[:,1,:5])
    assert np.all(v[:,1:,5:]==v[:,1:2,5:])
    hit = d['approach'][:,:,18]>0
    forward = hit&(d['departure'][:,:,3]>0)
    win = d['win']
    stable = d['stress'].all(2)
    assert stable[:,0].all() and not (stable&~win).any() and not (win&~forward).any()
    return dict(roles=list(ROLES),contact=rates(hit),forward=rates(forward),legal=rates(win),stable=rates(stable),
                decision=decision(rates(stable)),launches=len(set(launch[ids])),
                trials=int(win.size+2*win.sum()),cpu=meta['cpu'],
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in (ROOT/'checks.json',Path(__file__))})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d)
