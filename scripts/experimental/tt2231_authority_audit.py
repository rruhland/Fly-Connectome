"""Separate timing and offer-specific recoverability from the original wins."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2230_postbounce_authority as U
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2231_authority_audit')


def load():
    paths = [U.PLAN,Path(__file__),Path(U.__file__),U.E.B.DATA]
    parts = []
    for k in range(4):
        path = U.ROOT/f'part-{k}.npz'
        paths.extend([path,path.with_suffix('.json')])
        assert _read(path.with_suffix('.json'))==dict(data=_hash(path),plan=_hash(U.PLAN))
        with np.load(path) as f:
            parts.append(dict(f))
    d = {k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    order = np.lexsort((d['sign'],d['i']))
    return {k:v[order] for k,v in d.items()},paths


def report():
    d,paths = load()
    old = U.C.load()
    ids = np.flatnonzero(old['legal'][:,96])
    np.testing.assert_array_equal(d['i'],np.repeat(ids,2))
    np.testing.assert_array_equal(d['sign'],np.tile([-1,1],len(ids)))
    np.testing.assert_array_equal(d['j'],np.argmax(d['trace'][:,:,5]>0,axis=1))
    np.testing.assert_array_equal(d['original'],old['approach'][d['i'],96,0])
    with np.load(U.E.B.DATA) as f:
        v = f['v']
        shift = v[d['i'],len(U.E.B.ROLES)+U.E.B.MM.index(1.)*6+4+(d['sign']>0),1]
        delta = 1000*(shift-v[d['i'],0,1])
        np.testing.assert_allclose(d['trace'][:,0,2]-f['s'][d['i'],2],d['sign']*.001,atol=1.e-12)
    lead = d['original']*60-d['j']
    assert min(lead)>0.
    y = d['legal'].astype(bool)
    base = y[:,0]
    options = y[:,1:].reshape(len(y),3,5,4)
    recover = options.any((2,3))&~base[:,None]
    def stats(mask):
        n = int(mask.sum())
        return dict(n=n,survive=int(base[mask].sum()),lost=int((~base[mask]).sum()),
            recovered=recover[mask].sum(0).tolist(),
            by_joint=(options[mask].any(3)&~base[mask,None,None]).sum(0).tolist(),
            lead=np.percentile(lead[mask],[10,50,90]).tolist() if n else [],
            mm=float(np.median(abs(delta[mask]))) if n else None)
    f = U.U.B.features(old['approach'][:,96],old['motion'][:,96])
    groups = {k:stats(v) for k,v in dict(all=ids.repeat(2)>=0,train=d['i']<31,held=d['i']>=31,
        rim=f['rim'][d['i']],face=f['face'][d['i']]).items()}
    g = groups['all']
    passed = 2*g['recovered'][1]>=g['lost'] and 4*g['recovered'][2]>=g['lost']
    return dict(pins=U.W.T.G.B.A.pins(paths),groups=groups,passed=passed)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['groups']['all'],s['passed'])
