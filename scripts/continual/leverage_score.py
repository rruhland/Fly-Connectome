"""CL127. Count gained and displaced returns including unavailable starts."""
from pathlib import Path
import numpy as np
from . import leverage as job, switched_access_score as prior, high_window_score as h
from .leverage import ROOT,b,_read,_write,digest


def load():
    files = {Path(__file__),Path(prior.__file__),Path(h.__file__),b.DATA}
    cpu = 0.
    rows = []
    for slot in range(4):
        f = ROOT/f'trial-{slot}.json'
        files.add(f)
        meta = _read(f)
        assert all(digest(k)==v for k,v in meta['pins'].items())
        cpu += meta['cpu']
        with np.load(f.with_suffix('.npz')) as d:
            rows.append(dict(d))
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]},cpu,files


def compare(d,y,mask):
    v = np.zeros((2,len(mask)),bool)
    sel = d['valid']&mask[d['index']]&y
    v[d['tool'][sel],d['index'][sel]] = True
    return dict(total=v.sum(1).tolist(),gain=np.flatnonzero(v[1]&~v[0]).tolist(),
                loss=np.flatnonzero(~v[1]&v[0]).tolist(),neither=np.flatnonzero(mask&~v.any(0)).tolist())


def report():
    d,cpu,files = load()
    fixed = d['original']
    idx = np.cumsum(fixed)-1
    for key in ('index','tool','valid','params','counts'):
        np.testing.assert_array_equal(d[key],d[key][fixed][idx])
    assert len(set(zip(d['tool'],d['index'])))==fixed.sum()==82
    assert np.all(d['counts'][:,3:]<=16)
    np.testing.assert_array_equal(np.bincount(idx),1+d['counts'][fixed,3:].sum(1))
    props = [np.unique(d['params'][d['tool']==j],axis=0) for j in range(2)]
    assert all(len(x)==1 for x in props)
    np.testing.assert_array_equal(props[0][:,6:],props[1][:,6:])
    assert not np.allclose(props[0][:,:3],props[1][:,:3])
    assert not np.allclose(props[0][:,3:6],props[1][:,3:6])
    with np.load(b.DATA) as f:
        high = f['forecast'][:,1]>1.04
    masks = dict(all=np.ones(len(high),bool),high=high,low=~high,
                 missed=np.isin(np.arange(len(high)),h.MISSED))
    outcomes = prior.measures(d)
    stats = {}
    for name,mask in masks.items():
        stats[name] = row = dict(n=int(mask.sum()))
        for j in range(2):
            take = (d['tool']==j)&mask[d['index']]
            ids = fixed&take
            c = d['counts'][ids]
            row[str(j)] = dict(stages=(c[:,:3]>0).sum(0).tolist(),sampled=int((c[:,3:].sum(1)>0).sum()),
                       invalid=d['index'][ids&~d['valid']].tolist(),trials=int((take&~fixed).sum()),
                       max_error=d['check'][take,1:].max(0).tolist())
        for source,sel in [('control',fixed),('teacher',~fixed),('union',np.ones(len(fixed),bool))]:
            row[source] = {key:compare(d,y&sel,mask) for key,y in outcomes.items()}
    def net(group,k='all_nine'):
        a,z = stats[group]['union'][k]['total']
        return z-a
    passed = net('high')>=3 and net('missed')>=2 and net('high','legal')>=0 and net('low')>=0
    return dict(stats=stats,advance=passed,body=[p[0,:6].tolist() for p in props],
                calls=int(d['tested'].sum()),cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['advance'],out['cpu'],out['calls'],out['body'])
    for name,r in out['stats'].items():
        print(name,r['n'],r['0'],r['1'])
        for k in ('control','teacher','union'):
            print(k,r[k]['contact']['total'],r[k]['legal']['total'],r[k]['all_nine'])
