"""Which motions use the available travel? Analyze completed trials only."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import desk_authority57 as teaching
from .return_cycle65_live import ROOT,bank,delivery

PLAN=ROOT/"REACH.md"


def measure(records):
    result=[]
    for j in range(4):
        cohort=[r for r in records if r["active"] and r["combined"]>=max(j-1,0)]
        reached=[r for r in cohort if j<len(r["clearance"])]
        failed=[r for r in reached if r["combined"]<j]
        def point(r):
            t=r["hits"][j][3]
            k=int(np.ceil(30.*t-1.e-9))-1
            u=np.asarray(r["command"])
            return np.r_[u[k,1:4],u[max(0,k-3),1:4],r["hits"][j][0],r["clearance"][j][1],t]
        values=np.array([point(r) for r in reached])
        if not len(values):
            break
        result.append(dict(offered=len(cohort),reached=len(reached),lift_no_height=sum(
                  bool(r["hits"][j][0]>.05) for r in failed),passed=len(reached)-len(failed),
                  at_shoulder_stop=int((values[:,0]==-34.).sum()),
                  median=np.median(values,0).tolist()))
    return result


def teacher(rows,filename,files):
    data=delivery.read(filename)
    files.add(filename)
    eligible=np.flatnonzero(np.asarray(data["final"])[:,:,1].min(axis=1)>=3)
    attempted=[rows[data["active"][i]] for i in eligible]
    p=np.array([r["params"] for r in attempted])
    u=np.array(data["commands"])[eligible]
    path=delivery.sim.Court(p,bank.prior.kernels()[0]).advance(u,dense=True)
    from . import pitch_field as score
    files.add(Path(score.__file__))
    out=[]
    for row,v,s in zip(attempted,u,path,strict=True):
        hits=teaching.c.contacts(s[:row["end"]])
        clearance=score.common_heights(s[:row["end"]],teaching.c)
        run=score.streak(hits,clearance,.045)
        assert run>=3
        out.append(dict(active=True,hits=hits,command=v,clearance=clearance,combined=run))
    return measure(out)


def main():
    start=process_time()
    files={Path(__file__),PLAN,Path(teaching.__file__),Path(bank.__file__)}
    data={}
    for name in ("proxy-same","shift"):
        path=ROOT/(name+".json.gz")
        d=delivery.read(path)
        files.add(path)
        data[name]={k:measure(rows) for k,rows in d["groups"].items()}
    initial=teaching.records(files)
    data["teacher_desk"]=teacher(initial,teaching.ROOT/"joint.json.gz",files)
    source=bank.prior.ROOT/"practice.json.gz"
    files.add(source)
    data["teacher_practice"]=teacher(delivery.read(source)["rows"],bank.prior.ROOT/"teacher.json.gz",files)
    for label,rows in (("online",data["proxy-same"]["carry"]),("teacher",data["teacher_desk"]),
                       ("training",data["teacher_practice"])):
        print(label,[(a["reached"],a["at_shoulder_stop"],a["median"][:3]) for a in rows])
    with (ROOT/"reach.json").open("x") as f:
        json.dump(dict(data=data,pins=delivery.pins(files),cpu=process_time()-start),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
