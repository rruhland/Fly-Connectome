"""Measure prediction before observing at the target. No game records enter the readout."""
from pathlib import Path
from copy import deepcopy
import json
import gzip
from time import process_time

import numpy as np

from . import rival_transit53 as eye, rival_share as revision
from .rival_clear47_play import match

ROOT=Path("artifacts/cl2053_rival_transit")
PLAN=ROOT/"PROTOCOL.md"
PRACTICE=ROOT.parent/"cl909_intercept_games/carry/live-3.json.gz"
GAMES=ROOT.parent/"cl2017_rival_guarded"
ROLES=("prior","unit","warm","frozen","cold","raw")


def examples(games):
    for i,g in enumerate(games):
        d={b["cue"]:b for b in g.get("trials",[]) if b.get("cue") is not None}
        offset=0
        for k,p in enumerate(g["points"]):
            calls=[r for r in g["requests"] if offset<=r["tick"]<offset+len(p["obs"])]
            for j,r in enumerate(calls):
                t=r["tick"]-offset
                end=min(r.get("recovery",t+offset+46)-offset,t+46)
                b=d.get(r["tick"],{})
                wide=(b.get("branch")=="wide" and b.get("trigger") is None)
                packets=[v[1] for v in p["obs"][t:end]]
                yield [i,k,j],wide,packets,np.asarray(r["choice"]["f"]),p["placements"]["delivered"][j]
            offset+=len(p["obs"])


def read(data,f,model,update):
    e=eye.Episode(model,f,update)
    forecast=f
    for x in data:
        y=e.read(x)
        if y is not None:
            forecast=y
        if e.target is not None:
            break
    return forecast,e


def trained(files):
    files.update([Path(__file__),PLAN,PRACTICE,Path(eye.__file__),Path(eye.cam.__file__)])
    prior=eye.Readout()
    first=json.load(gzip.open(PRACTICE))["games"]
    votes=[0,0]
    for index,_,data,f,event in examples(first):
        n=prior.n
        read(data,f,prior,True)
        votes[int(bool(event["near_landed"]))]+=prior.n-n
    return prior,votes


def panel(name,files,prior):
    paths=[GAMES/f"{name}-{j}.json.gz" for j in range(24)]
    files.update(paths)
    warm=deepcopy(prior)
    cold=eye.Readout()
    evidence=[]
    updates=[0,0]
    for index,wide,packets,f,event in examples([json.load(gzip.open(p))["game"] for p in paths]):
        start=cold.n
        prediction,stream=read(packets,f,warm,True)
        untrained,c=read(packets,f,cold,True)
        if cold.n>start:
            updates[int(bool(event["near_landed"]))]+=1
        if not wide:
            continue
        assert len(packets)>eye.K
        static,_=read(packets,f,prior,False)
        raw=stream.key[0] if stream.key is not None else f
        unit=revision.update(f,packets[0],packets[4],1.,"unit")
        models=[f,unit,prediction,static,untrained,raw]
        evidence.append(dict(index=index,predictions={k:v.tolist() for k,v in zip(ROLES,models,strict=True)},
                        n=start,label=stream.target.tolist() if stream.target is not None else None,
                        eligible=stream.key is not None,legal=bool(event["near_landed"])))
    assert cold.n==warm.n-prior.n==sum(updates)
    return dict(updates=updates,rows=evidence)


def metrics(rows):
    supported=[r for r in rows if r["label"] is not None]
    value=np.array([list(r["predictions"].values()) for r in supported])
    labels=np.array([r["label"] for r in supported])
    error=abs(value-labels[:,None,:])
    err=error[:,:,2]*60
    large=err[:,0]>2.
    def mae(mask):
        d=err[mask]
        return dict(zip(ROLES,d.mean(axis=0).tolist())) if len(d) else {}
    total=mae(slice(None))
    tail=mae(large)
    return dict(n=len(rows),eligible=sum(r["eligible"] for r in rows),scored=len(err),
                large=int(large.sum()),average=total,on_large=tail,early=mae(slice(None,10)),
                later=mae(slice(10,None)),absolute=dict(zip(ROLES,error.mean(axis=0).tolist())),
                passes=bool(tail and all(d["warm"]<.75*d["prior"] for d in [total,tail])))


def main():
    t=process_time()
    files={Path(revision.__file__),Path(revision.optics.__file__)}
    prior,votes=trained(files)
    groups={name:panel(name,files,prior) for name in ["earlier","next"]}
    scoped={k:metrics(d["rows"]) for k,d in groups.items()}
    total=metrics([r for d in groups.values() for r in d["rows"]])
    assert total["n"]==98
    result=dict(votes=votes,groups=groups,panels=scoped,total=total,
                pins=match.pins(files),cpu=process_time()-t)
    print(votes,total,flush=True)
    with (ROOT/"reading.json").open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
