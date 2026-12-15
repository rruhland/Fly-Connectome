"""CL106. Count gains and displacements from the fixed preparatory pose."""
from pathlib import Path
import numpy as np
from . import exit_speed_score as speed
from .central_recovery import ROOT,_read,_write,digest,base,central


def score(d,changed):
    orig = d['role']==0
    first = d['role']==2
    idx = np.cumsum(orig)-1
    ids = idx[first]
    assert orig.sum()==len(set(ids))==45
    np.testing.assert_array_equal(d['index'][first],changed['index'])
    old = base.prior.measures(d)
    valid = changed['ready']
    raw = base.prior.measures({k:v[valid] for k,v in changed.items()})
    assert not changed['tested'][~valid].any()
    passed = {k:np.zeros_like(valid) for k in raw}
    for key,y in raw.items():
        passed[key][valid] = y
    hit = base.available(idx,old['contact'],45)
    shallow = d['depth'][orig]<1.10
    panel = d['index'][orig,0]
    masks = dict(all=panel>=0,shallow=shallow,deep=~shallow,misses=~hit,first=panel==0,second=panel==1)
    def compare(k,subset):
        y,z = old[k][first],passed[k]
        left,right = [base.available(ids,v,45) for v in (y,z)]
        historical = base.available(idx,old[k],45)
        return dict(paired=[int(v[subset[ids]].sum()) for v in (y,z,~y&z,y&~z)],
                    coverage=[int(v[subset].sum()) for v in (left,right,left|right,historical,historical|right)],
                    **base.delta(left,right,subset),new=np.flatnonzero(~historical&right&subset).tolist())
    stats = {k:dict(n=int(v.sum()),**{name:compare(name,v) for name in old}) for k,v in masks.items()}
    # Exploratory. Measure actual speed and timing on newly reachable shots.
    m = speed.motion(changed)
    def motion(mask):
        take = mask[ids]&passed['contact']
        inside = take&m['face']
        def med(x):
            finite = x[inside&np.isfinite(x)]
            return float(np.median(finite)) if len(finite) else None
        speed_actual = m['speed']
        return dict(touches=int(take.sum()),interior=int(inside.sum()),
                    positive=int((inside&(speed_actual>0)).sum()),
                    interior_legal=int((inside&passed['legal']).sum()),
                    requested=med(d['target'][first,19]+.10),actual=med(speed_actual),
                    forward=med(m['forward']),ticks=med(60*(changed['approach'][:,0]-d['target'][first,0]) - base.job.LEAD))
    detail = {label:motion(mask) for label,mask in [('misses',~hit),('other_shallow',shallow&hit),('deep',~shallow)]}
    missed = np.flatnonzero(~hit)
    pan = d['target'][first,7]
    farther = abs(pan-d['q'][first,0])>abs(pan-d['q0'][first,0])
    away = ~base.available(ids,~farther,45)
    a = stats['shallow']['all_nine']
    advance = len(stats['misses']['all_nine']['gain'])>=2 or len(a['gain'])>=3
    replace = advance and len(a['gain'])>len(a['loss']) and not stats['deep']['all_nine']['loss']
    rows = np.unique(ids,return_index=True)[1]
    times = changed['steps'][rows]
    return dict(stats=stats,motion=detail,missed=missed.tolist(),pan_away=np.flatnonzero(away).tolist(),
                early_end=np.flatnonzero(~valid[rows]).tolist(),steps=np.percentile(times,[0,50,100]).tolist(),
                trials=int(valid.sum()),calls=int(changed['tested'].sum()),advance=advance,replace=replace)


def report():
    prior,_,refs = base.prior.load()
    d,_,files = base.load()
    new,cpu,pins = base.load(ROOT)
    goal = central(prior)
    np.testing.assert_array_equal(new['goal'],np.broadcast_to(goal,new['goal'].shape))
    files.update([Path(__file__),Path(speed.__file__),*refs,*pins])
    return dict(**score(d,new),goal=goal.tolist(),cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('stats','pins')})
    for k,s in d['stats'].items():
        print(k,s['n'],s['contact']['coverage'],s['legal']['coverage'],s['all_nine'])
