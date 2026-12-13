"""Score fixed correction attempts without selecting on a privileged outcome."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2351_direction_trials as T
from .tt4_transfer_trial import _read,_write,_hash

D = T.D
ROOT = Path('artifacts/tt2352_direction_audit')


def load():
    assert all(_hash(Path(f))==v for f,v in _read(T.PLAN)['pins'].items())
    with np.load(D.DATA) as f:
        z = dict(f)
    for k,v in D.build().items():
        np.testing.assert_array_equal(v,z[k])
    d = D.B.load()
    ii = z['body']
    assert np.all(~d['paid'][ii]) and np.all(d['paid'][z['partner'][ii]])
    assert np.array_equal(d['k'][ii],d['k'][z['partner'][ii]])
    assert np.all(np.diff(np.sort(d['k'][ii],axis=1),axis=1)>0)
    files = [Path(__file__),T.PLAN,D.DATA]
    parts = []
    for j in range(3):
        f = T.ROOT/f'part-{j}.npz'
        files.extend([f,f.with_suffix('.json')])
        assert _read(files[-1])==dict(data=_hash(f),plan=_hash(T.PLAN))
        with np.load(f) as pack:
            parts.append(dict(pack))
    ix = np.argsort(np.concatenate([r['k'] for r in parts]))
    data = {k:np.concatenate([r[k] for r in parts])[ix] for k in parts[0]}
    np.testing.assert_array_equal(data['k'],np.arange(63))
    np.testing.assert_array_equal(data['prefix'],z['prefix'])
    for old,new in [('paid','win'),('hit','hit'),('cost','cost')]:
        prior = d[old][d['k']>=14].reshape(63,24)[:,:6]
        np.testing.assert_allclose(prior,data[new][:,:6],rtol=0,atol=1.e-9)
    return z,data,files


def report():
    z,d,files = load()
    base = d['win'][:,:6]
    y = d['win'][:,6:].reshape(63,6,len(D.MODES),3)
    robust = (d['win']&d['shifts'].all(2))[:,6:].reshape(y.shape)
    result = {}
    for name,sl in [('rapid',slice(20)),('drill',slice(20,63))]:
        failed = ~base[sl]
        missing = failed.all(1)
        rows = {}
        for j,mode in enumerate(D.MODES):
            win = y[sl,:,j]
            solved = win.any(2)&failed
            first = win.argmax(2)[:,:,None]
            stable = np.take_along_axis(robust[sl,:,j],first,axis=2)[:,:,0]&solved
            new = missing&solved.any(1)
            rows[mode] = dict(first=int((win[:,:,0]&failed).sum()),three=int(solved.sum()),
                paired=int(stable.sum()),approaches=int(solved.any(1).sum()),new=int(new.sum()),
                first_column=int(solved[:,0].sum()),single_column=int((win[:,0,0]&failed[:,0]).sum()))
        result[name] = dict(failed=int(failed.sum()),missing=int(missing.sum()),
            fallback=int((failed&~z['valid'].reshape(63,6)[sl]).sum()),scores=rows)
    def pooled(mode,key):
        return sum(v['scores'][mode][key] for v in result.values())
    passed = (all(v['scores']['body']['three']>=v['scores'][m]['three']+2
                  for v in result.values() for m in ('shuffle','reverse'))
              and all(pooled('body','three')>pooled(m,'three')
                      and pooled('body','paired')>=pooled(m,'paired') for m in ('copy','local')))
    return dict(pins=D.S.W.T.G.B.A.pins(files),result=result,passed=passed)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['result'],s['passed'])
