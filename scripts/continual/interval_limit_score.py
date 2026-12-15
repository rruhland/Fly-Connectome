"""CL207. Separate pose forecaster errors from finite-interval reconstruction."""
from pathlib import Path
from time import process_time
import numpy as np
from . import interval_limit as runner
from .interval_limit import ROOT,DATA,effect,LEAD,digest,_write,_read


def measure(path,t):
    current = np.floor(t).astype(int)
    assert current.min()>=1 and current.max()+1<path.shape[2]
    i,j = np.indices(t.shape)
    def past(k):
        before = path[i,j,k-1]
        last = path[i,j,k]
        return dict(center=last[...,:3],face=last[...,3:],speed=60*(last-before)[...,:3])
    common = np.broadcast_to(np.min(current,axis=1,keepdims=True),current.shape)
    return dict(secant=effect.sample(path,t),past=past(current),common=past(common))


def grade(arm,record,q,pad,prior):
    u = record['u'][:,:,LEAD:]
    a,p = record['approach'],record['pre']
    hit = a[...,18]==1
    t = (a[...,0]*60-.125-LEAD+pad[:,None]).round(5)
    changed = (abs(u-u[:,:1])>1.e-10).any(3)
    altered = np.any(changed&(np.arange(32)<np.minimum(t,t[:,:1])[...,None]),axis=2)
    i,k = np.where(altered&hit&hit[:,:1])
    assert len(i)==prior['n']
    pick = np.column_stack((np.zeros_like(k),k))
    def select(a):
        return a[i[:,None],pick]
    target = dict(center=select(a[...,4:7]),face=select(a[...,7:10]),speed=select(p[...,12:15]))
    path = arm.pose(select(q).reshape(-1,5)).reshape(len(i),2,33,6)
    poses = measure(path,select(t))
    stats = {}
    for key,y in target.items():
        preds = {k:v[key] for k,v in poses.items()}
        assert all(np.isfinite(v).all() for v in preds.values())
        stats[key] = effect.metrics(y,preds)
        np.testing.assert_allclose(stats[key]['zero']['mean'],prior['actual'][key]['zero']['mean'])
        stats[key]['forecast'] = prior['actual'][key]['varied']
    return dict(n=len(i),components=stats)


def report():
    start = process_time()
    d,b,_,_,_,arm,_,files = effect.practice.prior.samples()
    z = effect.archive(runner,files)
    result = effect.ROOT/'results.json'
    old = _read(result)
    assert all(digest(k)==v for k,v in old['pins'].items())
    groups = [grade(arm,v,z['q'+str(k)],b['start_pad'][v['index']],old['archives'][k])
              for k,v in enumerate(runner.banks(d,files))]
    def test(g):
        err = g['components']['speed']
        return err['secant']['mean']<=.70*err['zero']['mean'],err['forecast']['mean']>=2*err['secant']['mean']
    checks = np.array(list(map(test,groups))).all(0)
    files.update([Path(__file__),Path(effect.__file__),result])
    return dict(groups=groups,secant=bool(checks[0]),forecast=bool(checks.all()),
                cpu=_read(ROOT/'checks.json')['cpu']+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['secant'],r['forecast'],r['cpu'])
    for g in r['groups']:
        for key,c in g['components'].items():
            print(key,{k:round(v['mean'],5) for k,v in c.items()})
