"""CL119. How much post-bounce discrimination would be needed?"""
from pathlib import Path
import numpy as np
from .rebound import ROOT,DATA,_read,_write,digest


def projection(x):
    assert np.all(np.isfinite(x)) and (x[...,4]<0).all()
    dt = (-1.53-x[...,1])/x[...,4]
    assert (dt>0).all()
    return 1000*(x[...,2]+dt*(x[...,5]-4.905*dt))


def split(win,z):
    assert win.shape[0]==len(z)
    order = np.argsort(z)
    ok = np.flatnonzero(win.all(0))
    if len(ok):
        return dict(actions=[int(ok[0])]*2,gap=None,at=None)
    best = None
    for i in range(1,len(z)):
        a,b = order[:i],order[i:]
        lo,hi = z[a[-1]],z[b[0]]
        u,v = np.flatnonzero(win[a].all(0)),np.flatnonzero(win[b].all(0))
        if len(u) and len(v) and hi>lo and (best is None or hi-lo>best['gap']):
            best = dict(actions=[int(u[0]),int(v[0])],gap=float(hi-lo),at=float((hi+lo)/2))
    return best


def report():
    path = ROOT/'checks.json'
    info = _read(path)
    assert all(digest(k)==h for k,h in info['pins'].items())
    with np.load(DATA) as f:
        d = dict(f)
    ids,y = d['index'],d['win']
    z = projection(d['state'][...,:6])
    error = projection(d['optical'])-z[:,4]
    witness = [split(a,b) for a,b in zip(y,z,strict=True)]
    choices = {str(g):np.array([v is not None and (v['gap'] is None or v['gap']>=g) for v in witness])
               for g in (0,5,10,20)}
    choices.update(base=y[:,:,0].all(1),fixed=y.all(1).any(1),perfect=y.any(2).all(1),
                   nominal=y[:,4,0],any_nominal=y[:,4].any(1))
    groups = {name:{k:ids[v&m].tolist() for k,v in choices.items()} for name,m in
              [('both',d['panel']>=0),('cl048',d['panel']==0),('cl064',d['panel']==1)]}
    def enough(a,b):
        gain = [len(g[b])-len(g[a]) for g in groups.values()]
        return gain[0]>=3 and min(gain)>0
    mae = float(np.median(abs(error)))
    def changes(v):
        return [dict(gained=ids[row&~v[:,0]].tolist(),lost=ids[~row&v[:,0]].tolist()) for row in v.T]
    return dict(groups=groups,thresholds=witness,median_abs_error=mae,error=error.tolist(),
                projections=z.tolist(),nominal=changes(y[:,4]),reliable=changes(y.all(1)),
                advance=bool(mae<5 and enough('fixed','10')),fixed=bool(enough('base','fixed')),
                calls=y.size,cpu=info['cpu'],pins={str(f.resolve().relative_to(Path.cwd())):digest(f)
                                                for f in (path,Path(__file__))})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['fixed'],r['median_abs_error'],r['calls'],r['cpu'])
    for k,group in r['groups'].items():
        print(k,{name:len(v) for name,v in group.items()})
