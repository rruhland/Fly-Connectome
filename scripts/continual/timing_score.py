"""CL258. Summarize matched causal choices and their robustness."""
from pathlib import Path
import numpy as np
from . import timing_trials as job
from .timing_trials import ROOT,ROLES,_read,_write,digest


def report():
    files = {Path(job.__file__),Path(__file__)}
    cpu = 0.
    for name in [f'cuts-{i}' for i in range(4)]+['panel']:
        path = ROOT/(name+'.json')
        files.add(path)
        d = _read(path)
        assert all(digest(p)==h for p,h in d['pins'].items())
        cpu += d['cpu']
    assert tuple(d['roles'])==ROLES
    rows = d['rows']
    y = np.array([r['award'] for r in rows])
    hit = np.array([r['hit'] for r in rows])
    ids = np.array([r['launch'] for r in rows])
    assert (hit|~y[:,:,0]).all() and len(set(ids))==12 and len(rows)==29
    active = [r for r in rows if r['decision'] is not None]
    errors = np.array([r['errors'] for r in active])
    changes = np.array([r['changed'] for r in active])
    writes = [0,0,0,0]
    for r in rows:
        if r['leg']==1:
            writes[1] = 0
        assert r['prior']==writes
        if r['decision'] is not None:
            assert r['decision']<r['label']
            writes[0] += 1
            writes[1] += 1
            writes[2 if r['award'][0][0] else 3] += 1
    def stats(i):
        delta = y[:,i,0].astype(int)-y[:,0,0]
        best = max([0]+[int(delta[ids==j].sum()) for j in set(ids)])
        return dict(legal=int(y[:,i,0].sum()),stable=int(y[:,i].all(1).sum()),touch=int(hit[:,i].sum()),
            rescued=int((delta>0).sum()),displaced=int((delta<0).sum()),margin=int(delta.sum())-best,
            changed=int(changes[:,i].sum()),median_ms=round(1000*float(np.median(abs(errors[:,i,2]))),2),
            first=int(y[:5,i,0].sum()))
    scores = {k:stats(i) for i,k in enumerate(ROLES)}
    a,b,c = (scores[k] for k in ROLES[:3])
    assert a['legal']==17
    advance = b['legal']>max(a['legal'],c['legal']) and b['stable']>=a['stable'] and b['margin']>0
    def improvement(name,x,z):
        return scores[name]['legal']>max(scores[x]['legal'],scores[z]['legal'])
    return dict(n=len(rows),writes=writes,advance=advance,full_carry=improvement('online','direct','reset'),
                time_carry=improvement('time_online','time','time_reset'),scores=scores,
                branches=int(12*len(rows)+2*y[:,1:,0].sum()),cpu=cpu,
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    data = report()
    _write(ROOT/'results.json',data)
    print({k:v for k,v in data.items() if k not in ('pins','scores')})
    for k,v in data['scores'].items():
        print(k,*v.values())
