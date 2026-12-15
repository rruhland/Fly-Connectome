"""CL271. Coverage of prior failures from three sources of practice information."""
from pathlib import Path
import numpy as np
from . import miss_practice as experiment
from .miss_practice import ROOT,ROLES,digest,_read,_write


def measure(d):
    y = d['award']
    x = d['target']
    present = np.isfinite(x[...,0])
    hit = d['approach'][...,18]==1
    won = y[...,0]
    stable = y.all(-1)
    assert (present|~hit).all() and (hit|~won).all()
    possible = stable.any((2,3))
    rows = []
    for j in range(len(y)):
        rows.append(dict(index=int(d['index'][j]),launch=int(d['launch'][j]),leg=int(d['leg'][j]),
                    proposed=present[j].sum((1,2)).tolist(),hit=hit[j].sum((1,2)).tolist(),
                    won=won[j].sum((1,2)).tolist(),stable=stable[j].sum((1,2)).tolist()))
    def launches(mask):
        return len(set(d['launch'][mask]))
    totals = {}
    for i,k in enumerate(ROLES):
        a,b,c,e = (v[:,i] for v in (present,hit,won,stable))
        totals[k] = dict(proposed=int(a.any((1,2)).sum()),touch=int(b.any((1,2)).sum()),
                   win=int(c.any((1,2)).sum()),stable=int(e.any((1,2)).sum()),stable_launches=launches(possible[:,i]),
                   first_loaded=int(c[:,2,0].sum()),stable_first=int(e[:,2,0].sum()),
                   new=int((possible[:,i]&~possible[:,0]).sum()))
    return dict(rows=rows,totals=totals,unique=int(d['unique'].sum()),branches=int(d['branches'].sum()))


def report():
    data = []
    files = {Path(__file__),Path(experiment.__file__)}
    cpu = 0.
    for i in (0,1):
        path = ROOT/f'trial-{i}.json'
        info = _read(path)
        assert tuple(info['roles'])==ROLES and all(digest(k)==v for k,v in info['pins'].items())
        files.update((path,path.with_suffix('.npz')))
        cpu += info['cpu']
        with np.load(path.with_suffix('.npz')) as f:
            data.append(dict(f))
    overall = measure({k:np.concatenate([v[k] for v in data]) for k in data[0]})
    totals = overall['totals']
    return dict(overall=overall,panels=[measure(v)['totals'] for v in data],cpu=cpu,
        practice=totals['forecast']['stable_launches']>=3,retrospective=totals['later']['new']>=3,
        future=totals['future']['new']>=3,limited=totals['future']['win']<8,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['overall']['totals'],r['overall']['branches'])
    for row in r['overall']['rows']:
        print(*row.values())
