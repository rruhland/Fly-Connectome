"""Rebuild perturbation groups and compare retained teacher outcomes."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2213_contact_tolerance as U
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2214_tolerance_audit')


def load():
    parts = []
    files = [U.PLAN,Path(__file__),Path(U.__file__),U.B.ROOT/'summary.json']
    for i in range(4):
        path = U.ROOT/f'part-{i}.npz'
        files.extend([path,path.with_suffix('.json')])
        assert _read(path.with_suffix('.json'))==dict(plan=_hash(U.PLAN),data=_hash(path))
        with np.load(path) as d:
            parts.append(dict(d))
    order = np.argsort(np.concatenate([r['i'] for r in parts]))
    d = {k:np.concatenate([r[k] for r in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(d['i'],np.arange(49))
    np.testing.assert_array_equal(d['shift'],U.translations())
    assert np.isfinite(d['mark']).all() and np.min(d['mark'][:,:,1])>.78
    return d,files


def report():
    d,files = load()
    old = U.C.load()
    f = U.B.features(old['approach'][:,96],old['motion'][:,96])
    y = d['legal'].astype(bool)
    won = y[:,0]
    np.testing.assert_array_equal(won,old['legal'][:,96])
    np.testing.assert_allclose(d['exit'][:,0],old['exit'][:,96],atol=1.e-10)
    axes = y[:,1:25].reshape(len(y),4,3,2)
    forecast = y[:,25:].reshape(len(y),3,2)
    splits = dict(train=np.arange(49)<31,held=np.arange(49)>=31,face=f['face'],rim=f['rim'],
                  all=np.ones(49,dtype=bool))
    stats = {}
    for k,b in splits.items():
        mask = b&won
        a = axes[mask]
        u = forecast[mask]
        errors = np.linalg.norm(d['shift'][mask,25::2],axis=-1)*1000
        stats[k] = dict(won=int(mask.sum()),both=a.all(-1).sum(0).tolist(),
            every_axis=a.all((2,3)).sum(0).tolist(),forecast=u.all(2).sum(0).tolist(),
            one_sign=u.sum(0).tolist(),mm=np.median(errors,axis=0).tolist())
    s = stats['held']
    return dict(pins=U.W.T.G.B.A.pins(files),stats=stats,material=2*s['forecast'][-1]<s['won'])


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['material'])
