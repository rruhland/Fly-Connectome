"""CL157. Check matching and conflicting registration decisions."""
from pathlib import Path
import numpy as np
from . import lateral_mount as job
from .lateral_mount import ROOT,digest,_read,_write


def load():
    rows,cpu = [],0.
    files = {Path(job.__file__),Path(__file__)}
    for s in range(4):
        path = ROOT/f'trial-{s}.json'
        z = _read(path)
        assert all(digest(f)==h for f,h in z['pins'].items())
        cpu += z['cpu']
        files.update([path,path.with_suffix('.npz')])
        with np.load(path.with_suffix('.npz')) as f:
            rows.append(dict(f))
    a = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    order = np.lexsort((a['index'],a['panel']))
    d = {k:v[order] for k,v in a.items()}
    assert not set(d['launch'][:103])&set(d['launch'][103:])
    for k,prior in enumerate(job.prior.load()[:2]):
        ix = d['panel']==k
        for key in ('index','launch','group','leg','estimate','onset','at_cue'):
            np.testing.assert_array_equal(d[key][ix],prior[key])
        ref = np.arange(ix.sum()),prior['fixed']
        np.testing.assert_array_equal(d['outcome'][ix,0,0],prior['outcome'][ref])
        np.testing.assert_allclose(d['u'][ix,0,0],prior['u'][ref],atol=1.e-10,rtol=0.)
    return d,cpu,files


def report_group(y):
    def by_placement(b):
        roles = []
        for k in range(3):
            r = b[:,k]
            ref = r[:,k,None]
            roles.append(dict(all=r.sum(0).tolist(),gain=(ref&~r).sum(0).tolist(),
                              lost=(~ref&r).sum(0).tolist(),upper=int(r.any(1).sum())))
        return roles
    nominal,stable = by_placement(y[:,:,:,0]),by_placement(y.all(3))
    diff = int((y[:,1,0,0]!=y[:,2,0,0]).sum())
    def net(role,j):
        return role['gain'][j]-role['lost'][j]
    passed = diff>=4 and all(net(nominal[k],3-k)>=3 and net(stable[k],3-k)>=2 and
                             net(nominal[k],0)>=2 for k in (1,2))
    return dict(n=len(y),nominal=nominal,stable=stable,different=diff,passed=passed)


def report():
    d,cpu,files = load()
    groups = [report_group(d['outcome'][ix]) for ix in (d['panel']==0,
                   (d['panel']==1)&(d['group']==0),(d['panel']==1)&(d['group']==1))]
    return dict(cpu=cpu,groups=groups,passed=all(r['passed'] for r in groups[1:]),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['cpu'],out['passed'])
    for g in out['groups']:
        print(g)
