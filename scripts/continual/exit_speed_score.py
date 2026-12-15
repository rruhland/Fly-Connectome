"""CL105. Verify the source of the rate correction and count paired effects."""
from pathlib import Path
import numpy as np
from . import advance_score as base,exit_speed as job
from .exit_speed import ROOT,_read,_write,digest


def motion(d):
    n = d['approach'][:,7:10].copy()
    n *= np.sign(n[:,1:2])
    gap = d['pre'][:,:3]-d['approach'][:,4:7]
    inside = np.linalg.norm(np.cross(gap,n),axis=1)<.076
    v,u = d['pre'][:,3:6],d['pre'][:,6:9]
    speed = (u*n).sum(1)
    pred = v+1.935*((u-v)*n).sum(1)[:,None]*n+[0.,.25,-.27]
    error = d['exit'][:,2:5]-pred
    return dict(face=inside&(d['approach'][:,18]==1),speed=speed,forward=d['exit'][:,3],
                residual=error[:,1],normal=(error*n).sum(1))


def bias(d):
    f = motion(d)
    mask = f['face']&~d['original']&(d['depth']<1.10)
    x = f['residual'][mask]
    return dict(n=len(x),cases=len(set(map(tuple,d['index'][mask]))),below=int((x<0).sum()),
                median=float(np.median(x)),normal=float(np.median(f['normal'][mask])))


def score(original,changed):
    take = (original['role']==1)&(original['depth']<1.10)
    before = {k:v[take] for k,v in original.items()}
    np.testing.assert_array_equal(before['index'],changed['index'])
    orig = original['role']==0
    idx = (np.cumsum(orig)-1)[take]
    mask = original['depth'][orig]<1.10
    panel = original['index'][orig,0]
    stats = {}
    for key,y in base.prior.measures(before).items():
        z = base.prior.measures(changed)[key]
        a,b = [base.available(idx,q,len(mask)) for q in (y,z)]
        stats[key] = dict(actions=[int(i.sum()) for i in (y,z,~y&z,y&~z)],
                          coverage=[int(i.sum()) for i in (a,b,a|b)],**base.delta(a,b,mask),
                          panels=[[int((i&(panel==k)).sum()) for i in (a,b)] for k in range(2)])
    old,new = [motion(group) for group in (before,changed)]
    face = old['face']&new['face']
    pairs = {k:np.percentile((new[k]-old[k])[face],[10,50,90]).tolist() for k in ('speed','forward')}
    nine,legal = stats['all_nine'],stats['legal']
    passed = (len(nine['gain'])>=len(nine['loss'])+2 and all(b>=a for a,b in nine['panels'])
              and legal['coverage'][1]>=legal['coverage'][0] and nine['actions'][1]>nine['actions'][0])
    return dict(stats=stats,paired=pairs,both=int(face.sum()),possible=int(mask.sum()),n=len(idx),
                calls=int(changed['tested'].sum()),changed=int(changed['changed'].sum()),advance=passed)


def report():
    original,_,old_files = base.load()
    changed,cpu,files = base.load(ROOT)
    earlier,_,refs = base.prior.load()
    assert set(earlier['launch']).isdisjoint(original['launch'])
    files.update([*old_files,*refs,Path(__file__),Path(base.__file__)])
    return dict(**score(original,changed),bias=bias(earlier),cpu=cpu,
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k!='pins'})
