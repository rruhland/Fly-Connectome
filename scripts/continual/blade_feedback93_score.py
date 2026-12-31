"""Reissue public histories. Retain actual movement and common-tape comparisons."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import blade_feedback93 as view
from .blade_feedback93 import ROOT,ORIG,EXTRA,ROLES,trial,panel,rig,play,delivery,c

OUT=ROOT/"summary.json"
TOOLS={"coupled":"legacy","shared":"desk_pitch"}|EXTRA


def replay(rows,tool,setups):
    res=[]
    for r in rows:
        p,k,camera,cfg=setups[r["i"]]
        a=rig.Court(p[r["j"]],k,r["stance"],**dict(cfg,tool=tool))
        dense=a.advance(np.array(r["command"])[None],dense=True)[0,:r["end"]].reshape(-1,26)
        hits=c.contacts(dense)
        heights=play.lift.common_heights(dense,c)
        score=play.lift.streak(hits,heights,.045)
        targets=dense[dense[:,c.CLOSING]>0].copy()
        samples=[]
        for event,h,peak in zip(targets,hits,heights,strict=True):
            samples.append([float(x) for x in
              [event[0],h[0],h[2],*peak,event[16],event[17],event[c.FLEX],np.arcsin(event[10])]])
        res.append(dict(n=score,start=r["start"],end=r["end"],events=samples))
    return res


def describe(data):
    counts=[sum(r["n"]>=k for r in data) for k in [1,2,3,4]]
    report=[]
    for k in range(3):
        rows=[r["events"][k] for r in data if len(r["events"])>k]
        if not rows:
            report.append(dict(n=0))
        else:
            a=np.asarray(rows)
            report.append(dict(n=len(a),mean=a.mean(axis=0).tolist(),
              median=np.median(a,axis=0).tolist(),powered=int(np.sum(a[:,1]>.05)),
              lateral_abs=float(np.abs(a[:,5]).mean())))
    return dict(counts=counts,events=report)


def observed(rows,ref):
    diff=lambda k:sum(r[k]!=q[k] for r,q in zip(rows,ref,strict=True))
    marks=change=0
    for r,q in zip(rows,ref,strict=True):
        for a,b in zip(r["log"],q["log"],strict=True):
            for f,g in zip(a[4],b[4],strict=True):
                marks+=1
                assert f["stamp"]==g["stamp"]
                change+=int(f["wrist"]!=g["wrist"])
    return dict(total=marks,wrist=change,different={k:diff(k) for k in
              ("start","end","stance","command","combined","reading","retained")},
              waits=sum(not r["active"] for r in rows),
              visible=sum(f["wrist"] is not None for r in rows for x in r["log"] for f in x[4]))


def losses(events):
    d=dict(no_third=0,slow=0,short=0,pair=0)
    for r in events:
        if r["n"]<1:
            continue
        if len(r["events"])<3:
            d["no_third"]+=1
        elif r["events"][2][1]<=.05:
            d["slow"]+=1
        elif r["events"][2][4]<.045:
            d["short"]+=1
        else:
            d["pair"]+=1
    assert d["pair"]==sum(r["n"]>=2 for r in events)
    return d


def main():
    t=process_time()
    files={Path(__file__),Path(view.__file__),Path(panel.__file__),view.PLAN}
    groups={}
    cost=0.
    for name in TOOLS:
        f=panel.ROOT/(name+"-0.json.gz") if name in ORIG else ROOT/(name+".json.gz")
        files.add(f)
        d=delivery.read(f)
        assert delivery.pins(map(Path,d["pins"]))==d["pins"]
        groups[name]={r:d["groups"][r] for r in ROLES}
        files.update(map(Path,d["pins"]))
        if name in EXTRA:
            cost+=d["cpu"]
    setups=[panel.source("shared",i) for i in range(8)]
    trace={}
    results={}
    for label,roles in groups.items():
        for role,rows in roles.items():
            assert len(rows)==64 and [(r["i"],r["j"]) for r in rows]==list(np.ndindex((8,8)))
            versions={}
            trace[label,role]=paths={}
            for name in ORIG+("translation","rigid"):
                values=replay(rows,TOOLS[name],setups)
                paths[name]=values
                versions[name]=dict(**describe(values),loss=losses(values))
            own="shared" if label=="detached" else label
            for r,item in zip(rows,paths[own],strict=True):
                assert r["combined"]==item["n"]
                assert len(r["clearance"])==len(item["events"])
            summary=versions[own]
            differences={k:observed(rows,groups[k][role]) for k in ORIG}
            results.setdefault(label,{})[role]=dict(responsive=summary,replays=versions,
                                delta=differences,stats=trial.audit.stats(rows))
            print(label,role,summary["counts"],summary["loss"],differences["shared"]["different"],
                  [p["counts"][1] for p in versions.values()],flush=True)
    path=ROOT/"intervals.json.gz"
    delivery.store(path,dict(data={k+"-"+role:v for (k,role),v in trace.items()}))
    files.add(path)
    with OUT.open("x") as f:
        json.dump(dict(panels=results,cpu=cost+process_time()-t,pins=delivery.pins(files)),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
