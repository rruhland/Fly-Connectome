"""CL149. Separate geometric access, actual drive and legal returns."""
from pathlib import Path
import numpy as np
from . import drive_budget as job
from .drive_budget import ROOT,grid,_read,_write,digest


def load():
    prior,_,files = grid.load()
    files.update([Path(__file__),Path(job.__file__)])
    shards,cpu = [],0.
    for slot in range(4):
        src = ROOT/f'trial-{slot}.npz'
        meta = src.with_suffix('.json')
        files.update([src,meta])
        info = _read(meta)
        assert all(digest(k)==v for k,v in info['pins'].items())
        cpu += info['cpu']
        with np.load(src) as z:
            shards.append(dict(z))
    d = {k:np.concatenate([z[k] for z in shards]) for k in shards[0]}
    sort = np.argsort(d['index'],kind='stable')
    d = {k:v[sort] for k,v in d.items()}
    take = d['role']==0
    ids = d['index'][take]
    np.testing.assert_array_equal(ids,np.flatnonzero(prior['index'][:,-1]>0))
    np.testing.assert_array_equal(d['outcome'][take],prior['outcome'][ids,:,0])
    for k in ('pre','approach'):
        np.testing.assert_array_equal(d[k][take],prior[k][ids,0])
    return d,prior,cpu,files


def diagnostics(d,mask):
    pre = d['pre'][mask]
    if not len(pre):
        return dict(n=0)
    a = d['approach'][mask]
    n = a[:,7:10]*np.sign(a[:,8:9])
    gap = pre[:,:3]-a[:,4:7]
    speed = (pre[:,6:9]*n).sum(1)
    predicted = pre[:,4]+1.935*(speed-(pre[:,3:6]*n).sum(1))*n[:,1]+.25
    exiting = d['exit'][mask]
    touch = a[:,18]==1
    intended = d['target'][mask,19]
    def med(v):
        return float(np.median(v)) if len(v) else None
    return dict(n=len(pre),z_mm=med(gap[:,2]*1000),distance_mm=med(np.linalg.norm(gap,axis=1)*1000),
                above=int(sum(gap[:,2]>0)),normal_speed=med(speed),requested=med(intended[np.isfinite(intended)]),
                predicted_forward=med(predicted),actual_forward=med(exiting[touch,3]),
                blade_forward=med(pre[:,7]),time=med(a[:,0]))


def comparison(d):
    # Match each legacy motion to its alternate on the same target.
    old = np.flatnonzero(d['role']==1)
    alt = np.flatnonzero(d['role']==2)
    lookup = {(d['index'][i],d['pair'][i]):i for i in alt}
    new = np.array([lookup.get((d['index'][i],d['pair'][i]),i) for i in old])
    assert len(alt)==len(lookup)==int((old!=new).sum())
    np.testing.assert_array_equal(d['target'][old],d['target'][new])
    assert np.all((old!=new)|~d['new'][old])
    return old,new


def group(d,prior,ids):
    row = np.isin(d['index'],ids)
    stock = np.flatnonzero(row&(d['role']==0))
    np.testing.assert_array_equal(ids,d['index'][stock])
    old,new = comparison(d)
    old,new = old[row[old]],new[row[new]]
    hit = d['approach'][:,18]==1
    paid = d['outcome'][:,0]
    stable = d['outcome'].all(1)
    miss = ~hit[stock]
    families = dict(stock=stock,old=old[d['old'][old]],budget=old[d['new'][old]],
                    old_new_rate=new[d['old'][old]],budget_new_rate=new[d['new'][old]],
                    plain=old,changed=new,union=np.union1d(old,new))
    scores = {}
    for name,y in dict(hit=hit,paid=paid,stable=stable).items():
        def available(ix):
            return np.isin(ids,d['index'][ix[y[ix]]])
        def delta(x,z):
            return [int(v.sum()) for v in (x,z,~x&z,x&~z)]
        sets = {k:available(ix) for k,ix in families.items()}
        scores[name] = dict(all={k:int(v.sum()) for k,v in sets.items()},
            missed={k:int(v[miss].sum()) for k,v in sets.items()},
            actions=delta(y[old],y[new]),inputs=delta(sets['plain'],sets['changed']),
            recoveries=ids[miss&sets['union']].tolist())
    physics = {k:diagnostics(d,ix) for k,ix in dict(misses=stock[miss],wins=stock[paid[stock]],
            bad=stock[~miss&~paid[stock]],plain=old[hit[old]],changed=new[hit[new]]).items()}
    a,b,g,l = scores['stable']['inputs']
    return dict(n=len(ids),miss=int(miss.sum()),scores=scores,physics=physics,
                access=(d['counts'][stock]>0).sum(0).tolist(),
                access_miss=(d['counts'][stock][miss]>0).sum(0).tolist(),
                rate=g-l>=2,opportunity=len(scores['stable']['recoveries'])>=4)


def report():
    d,p,cpu,files = load()
    panels = {}
    for j,label in enumerate(('earlier','stock')):
        ix = (p['index'][:,0]==j)&(p['index'][:,-1]>0)
        high = p['forecast'][:,1]>1.04
        panels[label] = {k:group(d,p,np.flatnonzero(v)) for k,v in dict(all=ix,high=ix&high,low=ix&~high).items()}
    return dict(panels=panels,cpu=cpu,passed={k:all(z['all'][k] for z in panels.values()) for k in ('rate','opportunity')},
           calls=len(d['role'])+2*int(sum((d['role']==0)|d['outcome'][:,0])),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['passed'],out['cpu'],out['calls'])
    for k,z in out['panels'].items():
        for name,q in z.items():
            print(k,name,q['miss'],q['access_miss'],[s['missed']['union'] for s in q['scores'].values()])
        for measure,v in z['all']['scores'].items():
            print(measure,v['all'],v['missed'],v['actions'],v['inputs'])
