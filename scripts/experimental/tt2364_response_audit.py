"""Compare same-arrival motion corrections, their reversals and random directions."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2363_local_response as C
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2364_response_audit')


def report():
    p = _read(C.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with np.load(C.DATA) as pack:
        d = dict(pack)
    for k,v in C.prepare().items():
        np.testing.assert_array_equal(v,d[k])
    delta = d['moves']-d['start'][:,None,:,None,:]
    np.testing.assert_allclose(delta[:,0],-delta[:,1],atol=1.e-12)
    np.testing.assert_allclose(np.linalg.norm(delta[:,0],axis=-1),np.linalg.norm(delta[:,2],axis=-1),
                               atol=1.e-12)
    _,b,_ = C.U.load()
    ids = np.arange(C.S.N)[:,None]
    assert not b['own'][ids,d['source']].any()
    ref = _read(C.G.ROOT/'summary.json')['rows']
    gap = np.array([not r['covered'] for r in ref])
    f = C.B.features(d['approach'],d['motion'])
    shape = (C.S.N,3,24)
    paid = d['win'].reshape(shape)
    paired = paid&d['shifts'].all(2).reshape(shape)
    face = f['face'].reshape(shape)
    stats = {}
    for label,mask in [('gap',gap),('covered',~gap)]:
        scores = {}
        for j,mode in enumerate(C.MODES):
            def count(v):
                a = v[:,j]
                return dict(n=int(a[mask].sum()),ids=np.flatnonzero(mask&a.any(1)).tolist())
            scores[mode] = dict(face=count(face),won=count(paid),face_won=count(paid&face),
                paired=count(paired),face_paired=count(paired&face))
        stats[label] = scores
    sol = [len(stats['gap'][m]['paired']['ids']) for m in C.MODES]
    return dict(pins=C.S.W.T.G.B.A.pins([Path(__file__),C.DATA,C.PLAN]),stats=stats,
        passed=sol[0]>=max(3,2+max(sol[1:])))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)
