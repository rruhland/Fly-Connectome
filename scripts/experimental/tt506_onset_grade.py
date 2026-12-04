"""Release-excluded attained-memory imitation diagnostic, not a performance gate."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import tt506_onset_memory as t
from .tt4_transfer_trial import _hash, _read, _write


def grade(core):
    p = t.seal()
    stock = t.stock
    stock.base.source.motor.worker([core])
    _,(_,_,stride,lo,hi) = stock.base.source.motor.WORLD[0]
    stride,lo,hi = (z[:5] for z in (stride,lo,hi))
    keys,targets,ready,ages,terms,groups = t.data()
    reports = []
    for group in t.FOLDS:
        train = ~np.isin(groups,group)
        new = t.heads(keys,targets,ready,ages,terms,train)
        old = stock.base.Player("raw")
        old_heads = {}
        for age in range(5):
            select = train & (ages==age)
            k=keys[select]
            old_heads[age] = (cKDTree(k),k,targets[select])
        for n in group:
            release_idx = np.flatnonzero(groups==n)
            record = _read(Path(p["demos"][n]))["record"]
            tape = record["public_demonstration"]
            ref = np.asarray([r["ref"][:5] for r in tape])
            issued = np.asarray([r["u"][:5] for r in tape])
            cheap = stock.CheapControls()
            goals = []
            for r in tape:
                x = None if r["x"] is None else np.asarray(r["x"])
                q,raw = (np.asarray(r[k]) for k in ("q","base_ref"))
                goals.append(cheap.observe(x,q,raw)[0][:5])
            last=np.zeros(len(tape),bool)
            for r in record["placements"]["delivered"]:
                if r["near_contact"] is not None and r["near_landed"]:
                    i=r["near_contact"]["step"]-1
                    last[max(0,i-7):i+1]=True
            masks = dict(age0=ages[release_idx]==0,memory=ready[release_idx],
                         paid_preimpact=ready[release_idx]&last)
            detail = dict(release=n)
            for name, mask in masks.items():
                idx=np.flatnonzero(mask)
                if len(idx)>640:
                    idx=idx[np.linspace(0,len(idx)-1,640,dtype=int)]
                if not len(idx):
                    continue
                u0,u1=[],[]
                for j in idx:
                    i=release_idx[j]
                    age=ages[i]
                    old.tree,old.keys,old.targets=old_heads[age]
                    d0=old.adjustment(keys[i])
                    d1=t.prediction(new[age],keys[i],terms[i]) if ready[i] else d0
                    for dest,delta in ((u0,d0),(u1,d1)):
                        u=np.clip((np.clip(goals[j]+delta,lo,hi)-ref[j])/stride,-.8,.8)
                        dest.append(u)
                a,b=np.asarray(u0),np.asarray(u1)
                strong=abs(issued[idx])>.13
                detail[name]=dict(clocks=len(idx),changed=int((abs(a-b).max(1)>.03).sum()),
                    max_delta=float(abs(a-b).max()),strong=int(strong.sum()),
                    old=float(np.mean((a-issued[idx])**2)**.5),new=float(np.mean((b-issued[idx])**2)**.5),
                    wrong_old=int(((a*issued[idx]<-.013)&strong).sum()),
                    wrong_new=int(((b*issued[idx]<-.013)&strong).sum()))
            reports.append(detail)
    summary={}
    for name in ("age0","memory","paid_preimpact"):
        r=[z[name] for z in reports if name in z]
        summary[name]=dict(old=float(np.mean([x["old"] for x in r])),
                           new=float(np.mean([x["new"] for x in r])),
                           changed=sum(x["changed"] for x in r),clocks=sum(x["clocks"] for x in r),
                           strong=sum(x["strong"] for x in r),wrong_old=sum(x["wrong_old"] for x in r),
                           wrong_new=sum(x["wrong_new"] for x in r))
    _write(t.ROOT/"diagnostic.json",dict(plan=_hash(t.PLAN),releases=reports,summary=summary))
    print(summary,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--core",default=3,type=int)
    grade(p.parse_args().core)
