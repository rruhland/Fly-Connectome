"""CL1983. Evaluate unseen pairs without crediting the first outcome to a different motor."""
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import drift_practice_train as train
from .drift_practice_train import pilot,motor,audit,c,ROOT,MODES

OUT=ROOT/"pairs.json.gz"


def choose(name,w,models,s):
    if name=="desk":
        return np.broadcast_to(w,(len(s),len(w))),np.zeros((len(s),3))
    mode=name.split("_")[0]
    if name.endswith("_reverse"):
        s=-s
    if name.endswith("_reset"):
        s=s*0.
    return motor.select(models[mode],s,mode)


def add(rows,more):
    for k,r in more.items():
        rows.setdefault(k,[]).extend(r)


def chunk(seed,lively,models,n=96):
    w=train.initial()
    a,b,labels=train.draw(seed,n,60,lively=lively)
    (s,seen),data,u,flags=train.first(a,w,seed+19)
    replay=c.Court(a.params)
    np.testing.assert_array_equal(data[:,:,-1,c.Q],replay.advance(u)[:,:,c.Q])
    held=replay.advance(np.repeat(u[:,-1:],15,axis=1))
    rows=dict(first=audit.measured(data,u,flags,held))
    for i,r in enumerate(rows["first"]):
        r.update(sign=int(labels[i,0]),cause=int(labels[i,1]),signal=float(s[i]),seen=bool(seen[i]))
    for role in ("desk",*MODES,"feedback_reset","feedback_reverse","posture_reset","posture_reverse"):
        v,offset=choose(role,w,models,s)
        rows[role]=train.advance(b,v,offset,True)
    return rows


def describe(rows,sign=None):
    by={}
    for role,r in rows.items():
        z=[row for row,a in zip(r,rows["first"],strict=True) if sign is None or a["sign"]==sign]
        v=by[role]=audit.summary(z)
        v["cost"]=float(np.mean([x.get("prepare",0.) for x in z]))
        if role!="first":
            reference=[row for row,a in zip(rows["desk"],rows["first"],strict=True)
                       if sign is None or a["sign"]==sign]
            v["change"]=[[sum(x["power"]>=n>y["power"] for x,y in zip(z,reference,strict=True)),
                          sum(y["power"]>=n>x["power"] for x,y in zip(z,reference,strict=True))]
                         for n in (1,2,3)]
    return by


def run():
    start=process_time()
    models={k:np.load(train.path(k))["weights"] for k in MODES}
    groups,descriptions={},{}
    for j,name in enumerate(("weak","variable")):
        rows=groups[name]={}
        for i in range(4):
            add(rows,chunk(198361+j*5+i,bool(j),models))
        descriptions[name]={key:describe(rows,sign) for key,sign in
                            (("all",None),("toward",1),("opposite",-1),("absent",0))}
        for k,t in descriptions[name]["all"].items():
            toward=descriptions[name]["toward"][k]
            print(name,k,t["runs"][:4],t["powers"],"toward",toward["runs"][:4],toward["powers"],
                  "cost",np.round(t["measured"][2:],1),round(t["cost"],1),flush=True)
    f=pilot.sources()|{Path(__file__),Path(train.__file__),Path(motor.__file__),Path(audit.train.__file__),
                       train.BANK,train.LEARN,pilot.PILOT,*[train.path(k) for k in MODES]}
    data=dict(groups=groups,summary=descriptions,cpu=process_time()-start,pins=pilot.pins(f))
    with OUT.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    run()
