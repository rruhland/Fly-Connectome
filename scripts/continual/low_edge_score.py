"""Recount all CL215 candidates and cross-launch reuse, including zero wins."""
from pathlib import Path
import numpy as np
from . import low_edge as study
from .low_edge import ROOT, digest, _read, _write, impact


def report():
    files = {Path(__file__)}
    ids = study.roster(files)
    _,b,m,_ = impact.load()
    rows = {}
    cpu = 0.
    for k in range(4):
        meta = ROOT/f'trial-{k}.json'
        z = _read(meta)
        assert all(digest(f)==h for f,h in z['pins'].items())
        cpu += z['cpu']
        files.update([meta,meta.with_suffix('.npz')])
        with np.load(meta.with_suffix('.npz')) as f:
            np.testing.assert_array_equal(f['design'],study.design())
            for j,i in enumerate(f['index']):
                assert int(i) not in rows
                rows[int(i)] = {key:f[key][j] for key in ('outcome','pre','approach','exit')}
    assert sorted(rows)==sorted(ids)
    assert len(set(b['launch'][ids]))==len(ids)
    results = []
    for i in ids:
        r = rows[i]
        hit = r['approach'][:,18]==1
        forward = hit&(r['exit'][:,1]==1)&(r['exit'][:,3]>0)
        nominal = r['outcome'][:,0]
        stable = r['outcome'].all(1)
        assert not (nominal&~hit).any()
        radius = impact.measurements(r)['radius']
        results.append(dict(index=i,launch=int(b['launch'][i]),prior=bool(m['outcome'][i,:,0].any()),
            prior_stable=bool(m['outcome'][i].all(1).any()),hit=int(hit.sum()),forward=int(forward.sum()),
            min_distance=float(np.nanmin(r['exit'][:,0])),first32=int(nominal[:32].sum()),
            nominal=np.flatnonzero(nominal).tolist(),stable=np.flatnonzero(stable).tolist(),
            radius=radius[nominal].tolist(),joints=r['approach'][nominal,10:15].tolist()))
    y = np.stack([rows[i]['outcome'] for i in ids])
    summary = dict(nominal=int(y[:,:,0].sum()),stable=int(y.all(2).sum()),
                   shared=np.flatnonzero(y[:,:,0].sum(0)>1).tolist(),
                   shared_stable=np.flatnonzero(y.all(2).sum(0)>1).tolist(),
                   branches=int((1+y.shape[1])*len(y)+2*y[:,:,0].sum()))
    return dict(pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files},
                cpu=cpu,rows=results,summary=summary)


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['summary'],d['cpu'])
    for r in d['rows']:
        print(r['index'],r['hit'],r['forward'],len(r['nominal']),len(r['stable']),round(r['min_distance'],4))
