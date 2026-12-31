"""Offline scope. The start time and all revised motions are unavailable to the actor."""
from pathlib import Path
from time import process_time
import numpy as np

from . import release_energy104 as app, impact_window99_score as check
from .release_energy104 import ROOT,teacher,delivery
PLAN=ROOT/"ACCESS.md"
SOURCE=teacher.ROOT/"shared.json.gz"


def shift(r,g,h):
    if g<=0 or h not in app.H:
        raise ValueError("invalid vertical rise")
    delta=int(round(30*(np.sqrt(2*(g+h*.001)/9.81)-np.sqrt(2*g/9.81))))
    if not r["active"]:
        return 60,0,np.zeros((60,5))
    a,b=r["start"]+delta,r["end"]+delta
    if b>60:
        raise ValueError("deadline")
    tape=np.zeros((60,5))
    tape[delta:]=r["command"][:60-delta]
    return a,b,tape


def apply(data,h):
    t=process_time()
    rows=[]
    for i in range(8):
        p,k,_,model=app.source(i,h)
        for j,x in enumerate(p):
            n=8*i+j
            r=data["groups"]["carry"][n]
            a,b,u=shift(r,data["gaps"][n],h)
            row=dict(i=i,j=j,start=a,end=b)
            if b:
                initial=teacher.origin(x,k,model,a)
                d=teacher.fit(initial,u,a,b,4,209900+n)
                v=np.array(d["command"])
            else:
                v=u
                d=None
            for key,w in zip(check.KEYS,(u,v,check.delayed(v,b),v),strict=True):
                cfg=dict(model,delay=model["delay"]+.005) if key=="longer" else model
                row[key]=check.verify(x,k,cfg,w,a,b,4)
            if b:
                check.check(row["prior"],d["base"])
                check.check(row["teacher"],d["best"])
            row["label"]=d
            rows.append(row)
        print(h,i,[sum(r["teacher"]["count"][0]>=z for r in rows) for z in (1,2,3,4)],
              round(process_time()-t,2),flush=True)
    files={PLAN,SOURCE,ROOT/"height-0.json.gz",Path(__file__),Path(check.__file__),
              Path(app.__file__),*map(Path,data["pins"]),*map(Path,delivery.read(SOURCE)["pins"])}
    delivery.store(ROOT/f"scope-{h}.json.gz",dict(rows=rows,height=h,cpu=process_time()-t,
                                  pins=delivery.pins(files)))


if __name__=="__main__":
    data=delivery.read(ROOT/"height-0.json.gz")
    assert delivery.pins(map(Path,data["pins"]))==data["pins"]
    for h in app.H[1:]:
        apply(data,h)
