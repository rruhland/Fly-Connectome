"""Stable and changed histories, postural memory alone varies between roles."""
from collections import deque
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import learned_aim146_change as earlier, learned_aim146_recall as policy
from .learned_aim146_change import prior,pilot,ROOT,delivery,sample,read

SEED = 2146400
TAPE = ROOT/"switch.npz"
OUT = ROOT/"switch.json"
PLAN = ROOT/"SWITCH.md"
ROLES = ("archive","clear","latest","carry","neutral","boundary")


def create(key,fit):
    args = fit["slope"],fit["aim"]
    if key in ("archive","clear"):
        return policy.Archive(*args,fit["rmse"],clear=key=="clear")
    state = policy.Memory(*args,mode="neutral" if key=="neutral" else "carry")
    if key == "latest":
        state.lessons = deque(maxlen=1)
    return state


def history(key,name,w,fit,d,changed):
    n,m = d.p.shape[:2]
    memories = [create(key,fit) for _ in range(n)]
    active = np.zeros((n,10))
    results = []
    for j in range(m):
        if changed and key=="boundary" and j in (6,12):
            memories = [create(key,fit) for _ in range(n)]
        target = np.array([h.propose() for h in memories])
        x,tape = sample(d,j,w,name,target,active)
        reached = tape[:,0,8:11]+target
        stats = []
        for i,h in enumerate(memories):
            f = read(tape[i])
            h.receive(f,reached[i],target[i])
            event = getattr(h,"event","")
            stats.append([f is not None,event=="new",event=="recalled",target[i,0]])
        results.append(np.column_stack((x[:,1:4],stats)))
    return np.stack(results,axis=1)


def summarize(z):
    a = z[0,:,:,0]
    out = {}
    for key,x in zip(ROLES,z,strict=True):
        np.testing.assert_array_equal(x[:,0],z[0,:,0])
        k = x[:,:,0]
        p = pilot.points(k)
        parts = []
        for start in (0,6,12):
            s = slice(start,start+6)
            parts.append(dict(total=pilot.counts(k[:,s]),index=p[:,s].sum(axis=0).tolist(),
                       first=pilot.counts(k[:,start]),later=pilot.counts(k[:,start+1:start+6]),
                       recalled=x[:,s,5].sum(axis=0).tolist(),new=x[:,s,4].sum(axis=0).tolist()))
        delta = (pilot.points(a)-p).sum(axis=1)
        out[key] = dict(count=pilot.counts(k),total=int(p.sum()),lifts=int(k.sum()),
                    weak=pilot.counts(x[...,1]),strong=pilot.counts(x[...,2]),
                    observed=int(x[...,3].sum()),recalled=int(x[...,5].sum()),new=int(x[...,4].sum()),
                    gains=[int(((a>=t)&(k<t)).sum()) for t in (1,2,3,4,8)],
                    losses=[int(((a<t)&(k>=t)).sum()) for t in (1,2,3,4,8)],
                    omit_best=int(delta.sum()-max(0,delta.max())),stages=parts)
    return out


def decision(report):
    stable = report["stable"]
    changed = report["changed"]
    def later(key):
        return sum(changed[key]["stages"][-1]["index"][1:])
    return dict(changes=changed["archive"]["total"]>=1.05*changed["carry"]["total"],
                preserved=stable["archive"]["total"]>=.97*stable["carry"]["total"],
                latest=later("archive")>later("latest"),
                retrieval=later("archive")-later("clear"))


def main():
    t = process_time()
    files = {PLAN,Path(__file__),Path(policy.__file__),Path(earlier.__file__),earlier.OUT}
    models,fits,_ = pilot.parameters(files)
    tapes = {}
    report = {}
    for name,w in models.items():
        rows = {}
        for changed in (False,True):
            case = "changed" if changed else "stable"
            bundle = []
            for i in range(8):
                d = earlier.draw(SEED+i) if changed else prior.sample(SEED+i,16,18,True)
                trials = [history(key,name,w,fits[name],d,changed) for key in ROLES[:-1]]
                boundary = history("boundary",name,w,fits[name],d,changed) if changed else trials[3]
                bundle.append(np.stack([*trials,boundary]))
            z = np.concatenate(bundle,axis=1)
            if changed:
                np.testing.assert_array_equal(tapes[name+"_stable"][:,:,:6],z[:,:,:6])
            tapes[name+"_"+case] = z
            rows[case] = summarize(z)
            print(name,case,round(process_time()-t,1),[(key,r["count"],r["total"],r["recalled"])
                  for key,r in rows[case].items()],flush=True)
        report[name] = dict(rows,decision=decision(rows))
    with TAPE.open("xb") as f:
        np.savez_compressed(f,**tapes)
    with OUT.open("x") as f:
        json.dump(dict(results=report,order=ROLES,pins=delivery.pins(files|{TAPE}),
                       cpu=process_time()-t),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
