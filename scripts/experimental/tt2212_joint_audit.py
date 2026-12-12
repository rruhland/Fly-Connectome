"""Replay each training update and account for successes outside practice."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2211_joint_practice as U
from .tt4_transfer_trial import _hash,_write,_read

ROOT = Path('artifacts/tt2212_joint_audit')


def stats(y):
    z = y[:,0]
    return dict(training=int(z[:31].sum()),fourth=int(z[31:43].sum()),
        varied=int(z[43:49].sum()),extra=int(z[49:].sum()),held=int(z[31:].sum()),
        stable=int(y[31:].all(1).sum()),indices=np.flatnonzero(z[31:]).tolist())


def report():
    paths = [Path(__file__),U.PLAN,U.P.DATA]
    banks = {}
    for mode in U.ROLES:
        f = U.ROOT/f'{mode}.npz'
        paths.extend([f,f.with_suffix('.json')])
        assert _read(f.with_suffix('.json'))==dict(data=_hash(f),plan=_hash(U.PLAN))
        with np.load(f) as d:
            banks[mode] = dict(d)
    b = banks['carry']
    assert len(set(b['prefixes']))==len(b['prefixes'])==61
    with np.load(U.P.DATA) as f:
        np.testing.assert_array_equal(b['prefixes'][:49],f['prefixes'])
        np.testing.assert_array_equal(b['outcomes'][:49,0,0,2],f['records'][:,0,0,-1])
        direct = U.L.infer(b['keys'],U.L.fit(b['keys'][f['idx']],f['z']))
    scores = dict(direct=stats(b['outcomes'][:,0,:,2]),initial=stats(b['outcomes'][:,0,:,0]))
    curve = {}
    for mode,d in banks.items():
        for key in ('prefixes','launches','keys'):
            np.testing.assert_array_equal(d[key],b[key])
        np.testing.assert_allclose(d['moves'][:,2],direct)
        obs = iter(d['records'])
        def replay(z):
            return next(obs)
        z,r,j = U.evolve(mode,replay)
        np.testing.assert_array_equal(z,d['z'])
        np.testing.assert_array_equal(j,d['chosen'])
        assert r.shape==(U.ROUNDS,31,3,U.BATCH)
        curve[mode] = [int(v[:,0,i].sum()) for v,i in zip(r,j,strict=True)]
        assert min(np.diff(curve[mode]))>=0
        for col,k in enumerate((0,-1)):
            np.testing.assert_array_equal(d['moves'][:,col]-z[k,j[k]],0.)
            np.testing.assert_array_equal(d['outcomes'][:31,0,0,col],r[k,:,0,j[k]])
        scores[mode] = stats(d['outcomes'][:,0,:,1])
    np.testing.assert_array_equal(banks['binary']['records'][0],b['records'][0])
    all_z = np.concatenate([d['z'].reshape(-1,10) for d in banks.values()])
    y = np.concatenate([d['records'][:,:,0].transpose(0,2,1).reshape(-1,31) for d in banks.values()])
    unique,ids,ix = np.unique(all_z,axis=0,return_index=True,return_inverse=True)
    np.testing.assert_array_equal(y[ids][ix],y)
    y = y[ids].astype(bool)
    coverage = dict(count=len(unique),covered=int(y.any(0).sum()),best=int(y.sum(1).max()),
                    histogram=np.bincount(y.sum(1)).tolist())
    a = scores['carry']
    passed = (a['held']>=9 and a['stable']>=4 and min(a[k] for k in ('fourth','varied','extra'))>=2
              and a['held']>=3+max(scores[k]['held'] for k in ('initial','direct')))
    contrast = {k:a['held']-scores[k]['held'] for k in ('cold','binary')}
    return dict(pins=U.W.T.G.B.A.pins(paths),curve=curve,scores=scores,coverage=coverage,
                contrast=contrast,passed=passed)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['coverage'],s['scores'],s['passed'])
