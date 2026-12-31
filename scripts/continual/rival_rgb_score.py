"""CL1962. Blind game exclusion and separate camera transfer."""
from pathlib import Path
import gzip
import json
from hashlib import sha256
from time import process_time

import numpy as np

from . import rival_rgb_capture as capture, rival_rgb_fit as approach, rally_pursuit as policy
from .rival_rgb_capture import ROOT

VIEW = 4


def read(panel):
    path = ROOT/f"camera-{panel}.json.gz"
    x = json.loads(gzip.decompress(path.read_bytes()))
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in x["pins"].items())
    return x


def records(data,t,kind):
    result = []
    flat = [(i,j+1,r) for i,g in enumerate(data["games"]) for j,r in enumerate(g["rows"])]
    for k,(i,j,r) in enumerate(flat):
        end = t if isinstance(t,int) else r["credit"]-r["start"]+int(t)
        if end<0 or end>=len(r["ball"]):
            continue
        other = flat[(k+1)%len(flat)][2] if kind=="wrong" else r
        x = approach.basis(r["ball"][:end+1],other["blade"][:end+1],use_images=kind!="ball")
        if x is not None:
            result.append((i,j,x,r["label"]))
    return tuple(map(np.array,zip(*result,strict=True)))


def report(practice,test,t,kind):
    old,_,features,labels = records(practice,t,"ball" if kind=="ball" else "rgb")
    games,legs,x,y = records(test,t,kind)
    pred = np.empty_like(y)
    for g in np.unique(games):
        mask = old!=g if practice is test else np.ones(len(old),dtype=bool)
        fit = approach.fit(features[mask],labels[mask])
        pred[games==g] = approach.predict(fit,x[games==g])
    side = (pred[:,0]>0)==(y[:,0]>0)
    low = np.array([policy.low(f) for f in y])
    return dict(n=len(x),side=int(side.sum()),low=int(low.sum()),low_correct=int(side[low].sum()),
                mae=np.abs(y-pred).mean(axis=0).tolist(),
                predictions=[[int(i),int(j),z.tolist()] for i,j,z in zip(games,legs,pred,strict=True)])


def lead(data):
    credit,inward = [],[]
    for g in data["games"]:
        for r in g["rows"]:
            award = r["credit"]-r["start"]
            first = next((k for k in range(award,len(r["ball"])) if r["ball"][k] is not None and
                          r["ball"][k][4]<-.85),len(r["ball"]))
            credit.append(award-VIEW)
            inward.append(first-VIEW)
    return dict(credit=np.percentile(credit,[0,50,100]).tolist(),
                inward=np.percentile(inward,[0,50,100]).tolist())


def main():
    start=process_time()
    practice,transfer = map(read,(909,914))
    rows = {}
    for key,test in (("practice",practice),("transfer",transfer)):
        rows[key] = dict(lead=lead(test))
        for t in (VIEW,8,12,16,20,"0"):
            for kind in (("ball","rgb","wrong") if t==VIEW else ("ball","rgb")):
                name = f"{kind}_{t}"
                r = report(practice,test,t,kind)
                if t!=VIEW or kind!="rgb":
                    r.pop("predictions")
                rows[key][name]=r
                print(key,name,r["side"],r["n"],r["low_correct"],r["low"],np.round(r["mae"],3))
        print(key,rows[key]["lead"])
    inputs = [ROOT/"TRANSFER.md",ROOT/"camera-909.json.gz",ROOT/"camera-914.json.gz",
              *[Path(m.__file__) for m in (policy,approach,capture)],Path(__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in inputs}
    capture.dump(ROOT/"results.json.gz",dict(rows=rows,pins=pins,cpu=process_time()-start,
                 camera_cpu=practice["cpu"]+transfer["cpu"]))


if __name__=="__main__":
    main()
