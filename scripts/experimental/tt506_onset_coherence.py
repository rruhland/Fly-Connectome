"""Measure whether TT506 actually keeps a consistent demonstration cohort across phases."""
from argparse import ArgumentParser
import os

import numpy as np
from scipy.spatial import cKDTree

from . import tt506_onset_memory as t
from .tt4_transfer_trial import _hash, _write


def compare(core):
    os.sched_setaffinity(0,{core})
    t.seal()
    keys,_,ready,ages,terms,groups=t.data()
    onset=np.arange(len(keys))-ages
    stats=[]
    for release in sorted(set(groups)):
        train=groups!=release
        trees={}
        for mode in ("ordinary","memory"):
            for a in range(5):
                use=train & (ages==a)
                if mode=="memory" and a>0:
                    use &= ready
                k=keys[use]
                if mode=="memory" and a>0:
                    k=np.c_[k,terms[use]]
                trees[mode,a]=(cKDTree(k),onset[use])
        def shares(mode,index):
            age=ages[index]
            if not ready[index]:
                mode="ordinary"
            x=keys[index] if mode=="ordinary" else np.r_[keys[index],terms[index]]
            tree,ids=trees[mode,age]
            d,j=tree.query(x,k=60,eps=.05)
            w=1./np.maximum(d,.05)**2
            return dict(zip(ids[j],w/w.sum()))
        indices=np.flatnonzero((groups==release)&(ages==0))
        if len(indices)>72:
            indices=indices[np.linspace(0,len(indices)-1,72,dtype=int)]
        for start in indices:
            for a in range(4):
                i,j=start+a,start+a+1
                if j>=len(keys) or onset[j]!=start or not ready[j]:
                    break
                for mode in ("ordinary","memory"):
                    left,right=shares(mode,i),shares(mode,j)
                    mass=sum(min(m,right.get(k,0.)) for k,m in left.items())
                    same=max(left,key=left.get)==max(right,key=right.get)
                    stats.append(dict(release=int(release),transition=a,mode=mode,
                                      common_mass=mass,same_first=bool(same)))
    summary={}
    for a in range(4):
        modes={}
        for mode in ("ordinary","memory"):
            v=[r for r in stats if r["transition"]==a and r["mode"]==mode]
            modes[mode]=dict(count=len(v),common_mass=float(np.mean([r["common_mass"] for r in v])),
                              same_first=float(np.mean([r["same_first"] for r in v])))
        summary[a]=modes
    _write(t.ROOT/"coherence.json",dict(plan=_hash(t.PLAN),summary=summary))
    print(summary,flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--core",type=int,default=3)
    compare(a.parse_args().core)
