"""CL261. Check directional effect and contact retention before fitting a policy."""
from pathlib import Path
import numpy as np
from . import range_trials as job
from .range_trials import ROOT,ctrl,digest,_read,_write


def metrics(d):
    y = d['award']
    won = y[:,:,0]
    stable = y.all(2)
    touch = d['approach'][:,:,18]==1
    exit = d['departure']
    seen = touch&(exit[:,:,1]==1)
    assert (seen|~won).all()
    v = exit[:,:,2:5]
    x = exit[:,:,5:8]
    # With no drag, a flat table, and ignoring the net, will the shot still
    # be above the table when it reaches the net plane?
    time = (v[:,:,2]+np.sqrt(np.maximum(0.,v[:,:,2]**2+19.62*(x[:,:,2]-.78))))/9.81
    short = seen&(v[:,:,1]>0)&(x[:,:,1]+time*v[:,:,1]<0)
    old = won[:,0]
    out = {}
    for k,name in enumerate(ctrl.ROLES):
        mask = seen[:,0]&seen[:,k]
        dv = v[mask,k]-v[mask,0]
        projected = dv@ctrl.REQUEST/np.linalg.norm(ctrl.REQUEST)
        direction = int(np.sum(projected*(-1 if name=='reverse' else 1)>0))
        saved = won[:,k]&~old
        retained = int((touch[:,0]&touch[:,k]).sum())
        out[name] = dict(hit=int(touch[:,k].sum()),kept=retained,legal=int(won[:,k].sum()),
            stable=int(stable[:,k].sum()),pairs=len(dv),signed=direction,
            median=np.round(np.median(dv,axis=0),4).tolist(),projected=round(float(np.median(projected)),4),
            rescued=int(saved.sum()),launches=len(set(d['launch'][saved])),stable_rescued=int((saved&stable[:,k]).sum()),
            lost=int((old&~won[:,k]).sum()),short=int(short[:,k].sum()),rescued_short=int((saved&short[:,0]).sum()),
            effect=bool(len(dv)>0 and direction*3>=len(dv)*2 and retained>=.85*touch[:,0].sum()))
    return out


def report():
    files = {Path(__file__),Path(job.__file__),Path(ctrl.__file__)}
    panels = []
    cpu = 0.
    for i in range(2):
        meta = ROOT/f'trial-{i}.json'
        d = _read(meta)
        files.update([meta,meta.with_suffix('.npz')])
        assert tuple(d['roles'])==ctrl.ROLES and tuple(d['modes'])==job.MODES
        assert all(digest(p)==h for p,h in d['pins'].items())
        cpu += d['cpu']
        with np.load(meta.with_suffix('.npz')) as f:
            panels.append(dict(f))
    results = {}
    branches = 0
    for i,mode in enumerate(job.MODES):
        a,b = [{k:v[d['mode']==i] for k,v in d.items()} for d in panels]
        all_cases = {k:np.concatenate([a[k],b[k]]) for k in a}
        x,z,both = map(metrics,(a,b,all_cases))
        for k,v in both.items():
            v['advance'] = bool(x[k]['effect'] and z[k]['effect'] and v['rescued']>=3
                             and v['launches']>=2 and v['stable_rescued']>=1)
        y = all_cases['award']
        branches += int(y[:,:,0].size+2*y[:,:,0].sum())
        union = y[:,[0,3,4],0].any(1)
        results[mode] = dict(A=x,B=z,combined=both,simple_coverage=int(union.sum()),
                             extra_coupled=int((y[:,1,0]&~union).sum()))
    return dict(results=results,cpu=cpu,branches=branches,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    data = report()
    _write(ROOT/'results.json',data)
    print(data['cpu'],data['branches'])
    for name,m in data['results'].items():
        print(name,m['simple_coverage'],m['extra_coupled'])
        for k,v in m['combined'].items():
            print(k,*v.values(),[(m[h][k]['signed'],m[h][k]['pairs'],m[h][k]['kept']) for h in ('A','B')])
