"""CL114. Paired lateral error and original versus reflected forecasts."""
from pathlib import Path
import numpy as np
from .lateral import ROOT,DATA,_read,_write,digest


def compare(a,b,ids):
    return dict(counts=[int(a.sum()),int(b.sum())],gain=ids[b&~a].tolist(),loss=ids[a&~b].tolist())


def panel(w,ids):
    a,b = w.transpose(2,0,1)
    return dict(n=len(ids),nominal=compare(a[:,4],b[:,4],ids),
                endpoints=compare(a[:,[0,4,8]].all(1),b[:,[0,4,8]].all(1),ids),
                all_nine=compare(a.all(1),b.all(1),ids),
                shifts=compare(a,b,np.broadcast_to(ids[:,None],a.shape)),by_shift=w.sum(0).tolist())


def report():
    path = ROOT/'checks.json'
    meta = _read(path)
    assert all(digest(k)==h for k,h in meta['pins'].items())
    with np.load(DATA) as f:
        d = dict(f)
    errors = {}
    for name in ['before','after']:
        e = d[name][:,:3]*1000
        errors[name] = dict(x_mae=float(abs(e[:,0]).mean()),mean_mm=float(np.linalg.norm(e,axis=1).mean()),
                            median_mm=float(np.median(np.linalg.norm(e,axis=1))))
    groups = {}
    for name,mask in [('all',d['panel']>=0),('cl048',d['panel']==0),('cl064',d['panel']==1)]:
        groups[name] = panel(d['win'][mask],d['index'][mask])
    def gain(k,measure):
        a,b = groups[k][measure]['counts']
        return b-a
    ok = (gain('all','nominal')>=0 and gain('all','all_nine')>=2 and
          all(gain(k,'shifts')>0 for k in ('cl048','cl064')))
    return dict(advance=ok,practice=errors,groups=groups,cpu=meta['cpu'],calls=d['win'].size,
                abs_change_mm=np.percentile(abs(d['shift'])*1000,[0,50,100]).tolist(),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in (path,Path(__file__))})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('pins','groups')})
    for k,g in d['groups'].items():
        print(k,{q:g[q] for q in ('nominal','endpoints','all_nine','shifts')})
