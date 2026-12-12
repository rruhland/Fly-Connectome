"""Compare the vertical tolerance of three teachers at identical offsets."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2215_vertical_practice as V
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2216_vertical_audit')
ROLES = ['original','face','vertical']


def load():
    paths = [V.PLAN,Path(__file__),Path(V.__file__),V.A.ROOT/'summary.json']
    parts = []
    for i in range(4):
        path = V.ROOT/f'part-{i}.npz'
        paths.extend([path,path.with_suffix('.json')])
        assert _read(path.with_suffix('.json'))==dict(data=_hash(path),plan=_hash(V.PLAN))
        with np.load(path) as f:
            parts.append(dict(f))
    seq = np.argsort(np.concatenate([p['i'] for p in parts]))
    data = {k:np.concatenate([p[k] for p in parts])[seq] for k in parts[0]}
    np.testing.assert_array_equal(data['i'],np.arange(49))
    return data,paths


def report():
    d,paths = load()
    old,face = V.C.load(),V.F.load()
    for j,teach in enumerate((old,face)):
        np.testing.assert_array_equal(d['selected'][:,j],teach['z'][:,96])
        for k in ('legal','approach','exit'):
            np.testing.assert_allclose(d[k][:,j,0],teach[k][:,96],atol=1.e-10)
    probe,_ = V.A.load()
    np.testing.assert_array_equal(d['legal'][:,0,[0,1,2,3,4,7,8]],probe['legal'][:,[0,5,6,11,12,17,18]])
    np.testing.assert_array_equal(d['y'][:,0,:,0],old['legal'][:,:24])
    assert np.all(np.diff(d['metric'].max(2),axis=1)>=0.)
    for i in range(49):
        j = d['metric'][i,-1].argmax()
        np.testing.assert_array_equal(d['selected'][i,2],d['z'][i,-1,j])
        np.testing.assert_array_equal(d['legal'][i,2,[0,3,4]],d['y'][i,-1,j])
    y = d['legal'].astype(bool)
    def stats(sl):
        return {role:[int(y[sl,j,:k].all(1).sum()) for k in (1,3,5,7,9)] for j,role in enumerate(ROLES)}
    data = dict(earlier=stats(slice(31)),fourth=stats(slice(31,43)),varied=stats(slice(43,49)),all=stats(slice(49)))
    v = data['all']['vertical']
    return dict(pins=V.W.T.G.B.A.pins(paths),stats=data,passed=v[0]>=30 and v[2]>=10 and v[3]>=6)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['passed'])
