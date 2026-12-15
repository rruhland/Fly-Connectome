"""CL147. Native opportunity counts for alternative interception targets."""
from pathlib import Path
import numpy as np
from . import virtual_target as job
from .virtual_target import ROOT,ACTIONS,_read,_write,digest


def load():
    files = {Path(__file__),Path(job.__file__)}
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'trial-{slot}.npz'
        meta = path.with_suffix('.json')
        files.update([path,meta])
        z = _read(meta)
        assert all(digest(f)==v for f,v in z['pins'].items())
        cpu += z['cpu']
        with np.load(path) as f:
            rows.append(dict(f))
    d = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    assert len(set(map(tuple,d['index'])))==len(d['index'])==103 and (d['index'][:,-1]>0).all()
    np.testing.assert_array_equal(d['tested'][:,1:],d['outcome'][:,0,1:])
    return d,cpu,files


def group(d,ix):
    y = d['outcome'][ix]
    hit = d['approach'][ix,:,18]==1.
    miss = ~hit[:,0]
    choices = np.count_nonzero(ACTIONS,axis=1)
    axes = dict(stock=choices==0,single=choices<=1,any=choices<=3)
    for i,name in enumerate('xyz'):
        axes[name] = choices==(ACTIONS[:,i]!=0)
    def summary(z):
        base = z[:,0:1]
        fixed = z.sum(0)
        return dict(ceiling={k:int(z[:,a].any(1).sum()) for k,a in axes.items()},
                    missed={k:int(z[miss][:,a].any(1).sum()) for k,a in axes.items()},
                    rescued=d['index'][ix][miss&z.any(1)].tolist(),
                    gained=(z&~base).sum(0).tolist(),lost=(base&~z).sum(0).tolist(),
                    best=int(fixed.argmax()),total=int(fixed.max()))
    z = dict(contact=summary(hit),legal=summary(y[:,0]),stable=summary(y.all(1)))
    passed = all(z[k]['missed']['any']>=n for k,n in zip(z,(3,2,1)))
    return dict(n=len(hit),miss=int(miss.sum()),passed=passed,**z)


def report():
    d,cpu,files = load()
    panels = {}
    high = d['forecast'][:,1]>1.04
    for i,key in enumerate(('earlier','stock')):
        ix = d['index'][:,0]==i
        panels[key] = dict(all=group(d,ix),high=group(d,ix&high),low=group(d,ix&~high))
    return dict(cpu=cpu,actions=ACTIONS.tolist(),native=int(d['tested'].size+2*d['tested'].sum()),
                panels=panels,passed=all(p['all']['passed'] for p in panels.values()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['cpu'],out['native'],out['passed'])
    for p in out['panels'].values():
        for k,v in p.items():
            print(k,v['n'],v['miss'],*[v[q]['missed']['any'] for q in ('contact','legal','stable')])
            if k=='all':
                for q in ('contact','legal','stable'):
                    print(q,v[q]['ceiling'],v[q]['missed'],v[q]['total'])
