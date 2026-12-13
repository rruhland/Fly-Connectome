"""Compare paired native sweeps and height sensitivity on training starts."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2240_full_drive as D
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2241_drive_audit')


def load():
    files = [Path(__file__),D.PLAN,Path(D.__file__),D.F.ROOT/'summary.json']
    parts = []
    for i in range(4):
        path = D.ROOT/f'part-{i}.npz'
        files.extend([path,path.with_suffix('.json')])
        assert _read(path.with_suffix('.json'))==dict(data=_hash(path),plan=_hash(D.PLAN))
        with np.load(path) as f:
            parts.append(dict(f))
    order = np.argsort(np.concatenate([v['i'] for v in parts]))
    data = {k:np.concatenate([v[k] for v in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(data['i'],np.arange(D.N))
    return data,files


def report():
    d,files = load()
    old = D.F.load()
    np.testing.assert_allclose(d['loss'][:,96],d['loss'][:,:96].min(1))
    assert abs(d['u']).max()<=.8
    f = D.B.features(d['check_approach'],d['check_motion'])
    paid = d['check_legal'].astype(bool)
    s = {}
    for j,(name,raw) in enumerate([('prior',old),('sweep',d)]):
        for k in ('legal','motion','exit','approach'):
            np.testing.assert_allclose(d['check_'+k][:,0,j],raw[k][:D.N,96],atol=1.e-10)
        valid = f['face'][:,0,j]
        hit = ~f['miss'][:,0,j]
        won = valid&paid[:,0,j]
        robust = won&paid[:,:,j].all(1)
        a = d['check_approach'][:,0,j]
        def describe(v):
            return D.B.describe(v[hit])
        s[name] = dict(touch=int(hit.sum()),face=int(valid.sum()),legal=int(paid[:,0,j].sum()),
            paid_face=int(won.sum()),paired=int(robust.sum()),ids=np.flatnonzero(won).tolist(),
            paired_ids=np.flatnonzero(robust).tolist(),timing=describe(a[:,0]*60),
            height=describe(d['check_motion'][:,0,j,2]),speed=describe(f['speed'][:,0,j]),
            outward=describe(d['check_exit'][:,0,j,3]),tilt=describe(f['normal'][:,0,j,2]))
    new = s['sweep']
    return dict(pins=D.W.T.G.B.A.pins(files),stats=s,passed=new['paid_face']>=10 and new['paired']>=5)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['passed'])
