"""Pilot with separate histories. No labels or apparatus metadata in the memory."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import measured_posture90 as earlier, learned_aim146_train as train
from .learned_aim146_lab import (inputs, actor, sample, read, prior, delivery, ROOT, STEPS)

TAPE = ROOT/"pilot.npz"
REPORT = ROOT/"pilot.json"
EARLY = Path("artifacts/cl2090_measured_posture/fit.json")
ROLES = ("carry","neutral","first","reverse","zero","requested","constant","earlier",
         "face_off","frozen")
SEED = 2146200


def parameters(files):
    data = json.loads(train.FIT.read_bytes())
    assert delivery.pins(map(Path,data["pins"])) == data["pins"]
    files.update({*map(Path,data["pins"]),Path(earlier.__file__),EARLY,Path(__file__),train.FIT})
    with np.load(train.PRACTICE,allow_pickle=False) as f:
        for name,fit in data["results"].items():
            assert train.fit(f[name]) == fit
    return inputs(files),data["results"],json.loads(EARLY.read_bytes())


class Older(earlier.Memory):
    def receive(self,flow,measured,target):
        if flow is None or flow.before is None:
            return False
        # CL2090 uses slots 0,1,5:11 only, skipping arc metadata at 2:5.
        return super().receive([flow.before,flow.after,0.,0.,0.,*measured,*target],target)


class Fixed:
    def __init__(self,level):
        self.target = (level,)*3

    def propose(self):
        return self.target

    def receive(self,flow,measured,target):
        assert tuple(target) == self.target
        return False


def memory(key, fit, old):
    if key == "earlier":
        return Older(old)
    if key == "constant":
        return Fixed(fit["constant"])
    mode = {"face_off":"carry","frozen":"neutral"}.get(key,key)
    return actor.Memory(fit["slope"], fit["aim"], mode)


def batch(d, w, name, role, fit, old):
    n,m = d.p.shape[:2]
    face = np.zeros((n,10))
    history = [memory(role,fit,old) for _ in range(n)]
    records = []
    mode = "frozen" if role in ("face_off","frozen") else "carry"
    for j in range(m):
        target = np.array([h.propose() for h in history])
        scores, trace = sample(d,j,w,name,target,face,mode)
        reached = trace[:,0,8:11]+target
        entries = []
        for i,h in enumerate(history):
            flow = read(trace[i])
            learned = h.receive(flow,reached[i],target[i])
            entries.append([flow.after if flow is not None else 0.,flow is not None,learned,
                            flow.before if flow is not None and flow.before is not None else 0.,
                            flow is not None and flow.before is not None])
        records.append(np.column_stack((scores,target,reached,entries)))
    return np.stack(records,axis=1)


def counts(z):
    return [int(np.sum(z>=k)) for k in (1,2,3,4,8)]


def summary(x):
    a = x[x[...,13]<STEPS]
    measured = x[...,27:30]
    target = x[...,24:27]
    return dict(count=counts(x[...,1]),weak=counts(x[...,2]),strong=counts(x[...,3]),
                by_offer=[counts(y) for y in x[...,1].T],
                lifts=int(np.sum(x[...,1])),active=len(a),median=float(np.median(x[...,1])),
                measured_jerk=900.*float(np.sqrt(a[:,15].sum()/a[:,16].sum())),
                issued_jerk=900.*float(np.sqrt((a[:,5].sum()/a[:,23].sum()-.000043)/.000090)),
                harsh=int(a[:,18].sum()),hold=np.percentile(a[:,20],[50,90,100]).tolist(),
                target=abs(target).mean(axis=(0,1)).tolist(),
                achieved=abs(measured).mean(axis=(0,1)).tolist(),
                shortfall=abs(target-measured).mean(axis=(0,1)).tolist(),
                lessons=int(np.sum(x[...,32])),covered=int(np.sum(x[...,31])))


def points(x):
    return (x>=2).astype(int)+(x>=3)


def compare(x,y):
    a,b = x[...,1],y[...,1]
    delta = (points(a)-points(b)).sum(axis=1)
    return dict(gained=counts(a)[0]-counts(b)[0],
                new=[int(((a>=k)&(b<k)).sum()) for k in (1,2,3,4,8)],
                lost=[int(((b>=k)&(a<k)).sum()) for k in (1,2,3,4,8)],
                net=int(delta.sum()),omitting=int(delta.sum()-max(0,delta.max())))


def results(z):
    x = dict(zip(ROLES,z,strict=True))
    a,b,c = (x[k][...,1] for k in ("carry","neutral","constant"))
    for role in ROLES[:6]+("earlier",):
        np.testing.assert_array_equal(x[role][:,0,:32],x["neutral"][:,0,:32])
    diffs = {role:compare(z[0],v) for role,v in x.items() if role != "carry"}
    advance = bool(points(a).sum()>=1.10*points(b).sum() and diffs["neutral"]["omitting"]>0
                   and np.sum(a>=1)>=.98*np.sum(b>=1) and a.sum()>b.sum()
                   and points(a).sum()>points(c).sum())
    return dict(roles={key:summary(v) for key,v in x.items()},diffs=diffs,advance=advance)


def main():
    files = set()
    t = process_time()
    models,fits,old = parameters(files)
    tapes = {}
    data = {}
    for name,w in models.items():
        batches = []
        for i in range(8):
            d = prior.sample(SEED+i,16,6,True)
            batches.append(np.stack([batch(d,w,name,role,fits[name],old) for role in ROLES]))
        tapes[name] = np.concatenate(batches,axis=1)
        data[name] = results(tapes[name])
        print(name,data[name]["advance"],[(role,x["count"],x["lifts"])
              for role,x in data[name]["roles"].items()],flush=True)
    with TAPE.open("xb") as f:
        np.savez_compressed(f,**tapes)
    with REPORT.open("x") as f:
        json.dump(dict(results=data,order=ROLES,cpu=process_time()-t,
                       pins=delivery.pins(files|{TAPE})), f,allow_nan=False,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
