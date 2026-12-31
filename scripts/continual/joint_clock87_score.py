"""Compare public reissue, activation, motion and effects under changed actuation."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import joint_clock87_panel as app
from .joint_clock87_panel import ROOT,ROLES,SETS,audit,rig,play,delivery,c

OUT=ROOT/"summary.json"
PREVIOUS=play.ROOT/"desk.json.gz"


def paired(rows):
    e=np.asarray([r["prep"]["settled"] for r in rows])
    q=np.asarray([r["stance"] for r in rows])
    active=(q!=0).any(axis=1)
    discrepancy=np.abs(e[active]-q[active])
    p=0. if not len(discrepancy) else float(discrepancy.mean(axis=0)[1:].mean())
    def stats(x):
        return np.percentile(x,[50.,95.,100.],axis=0).tolist()
    return dict(mean_pitch_difference=p,
           nonzero=int(active.sum()),error=stats(abs(e-q)),count_residual=stats(
               np.array([r["prep"]["late_q"] for r in rows])),
           final_face_mm=stats([r["prep"]["late_face"]*1e3 for r in rows]),
           held_before_mm=stats([r["prep"]["held_face"]*1e3 for r in rows]))


def replay(rows,params,cfg):
    counts=[]
    for r in rows:
        p,k=params[r["i"]]
        rigged=rig.Court(p[r["j"]],k,r["stance"],**cfg)
        x=rigged.advance(np.array(r["command"])[None],dense=True)
        data=x[:,:r["end"]]
        events=c.contacts(data)
        heights=play.lift.common_heights(data,c)
        n=play.lift.streak(events,heights,.045)
        counts.append([r["combined"],n])
    outcomes=np.asarray(counts)
    return dict(counts=counts,summary=[(outcomes>=i).sum(axis=0).tolist() for i in (1,2,3,4)],
                changed=int((outcomes[:,0]!=outcomes[:,1]).sum()))


def assess(name,files,fitted,weights,params,previous):
    src=ROOT/f"{name}.json.gz"
    files.add(src)
    d=delivery.read(src)
    assert d["name"]==name and d["settings"]==list(SETS[name])
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    files.update(map(Path,d["pins"]))
    cfg=app.settings(name)
    with app.exchange(cfg["delay"]):
        reads=audit.check(d,fitted,weights)
    for k,rows in d["groups"].items():
        assert len(rows)==64 and [(r["i"],r["j"]) for r in rows]==list(np.ndindex((8,8)))
    data=audit.summarize(d)
    paths=replay(previous["carry"],params,cfg)
    # The old simulation emitted a nominal 15 ms receipt, even for the
    # 7.5 ms response. A changed receipt can affect later proposals.
    data["historical"]={k:dict(different=sum(r["command"]!=q["command"]
        for r,q in zip(rows,previous[k],strict=True)),award_change=sum(
        r["combined"]!=q["combined"] for r,q in zip(rows,previous[k],strict=True)))
        for k,rows in d["groups"].items()}
    data.update(checked=reads,unique=d["unique"],cpu=d["cpu"],mechanical=paths,
                preparation={k:paired(rows) for k,rows in d["groups"].items()})
    print(name,reads,{k:r["combined"] for k,r in data["all"]["data"].items()},paths["summary"],flush=True)
    return data


def main():
    t=process_time()
    files={PREVIOUS,Path(__file__),*(Path(m.__file__) for m in
            (app,audit,audit.audit,audit.audit.audit,audit.audit.base,play,delivery))}
    previous=delivery.read(PREVIOUS)["groups"]
    params=[]
    for i in range(8):
        p,views,kernel=app.app.setup("desk",i)
        params.append((p,kernel))
    fitted,weights=app.app.weights()
    data={k:assess(k,files,fitted,weights,params,previous) for k in SETS}
    checks={}
    for key,item in data.items():
        a,b=item["all"]["pairs"]["legacy"]["combined"][:2]
        x,y=item["all"]["pairs"]["frozen"]["combined"][:2]
        checks[key]=dict(neutral=a["net"]>=0 and b["omitted"]>0,
                         updating=x["net"]>=0 and y["omitted"]>0)
    cost=sum(x["cpu"] for x in data.values())+process_time()-t
    print(checks,cost)
    with OUT.open("x") as f:
        json.dump(dict(panels=data,checks=checks,cpu=cost,pins=delivery.pins(files)),
                  f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
