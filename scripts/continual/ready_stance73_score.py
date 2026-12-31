"""Replay the chronological posture and player. Count waits, losses and effort."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import ready_stance73_panel as app, return_cycle65_score as audit
from .ready_stance73_panel import ROOT,ROLES,delivery,play,learned

OUT=ROOT/"summary.json"


def check(data,fitted,params):
    checked=0
    for k,rows in data["groups"].items():
        for r in rows:
            if r["j"]==0:
                stage,ctrl=app.start(fitted,k)
            assert r["trace"]==stage.save() and r["before"]==ctrl.save()
            setting=stage.propose()
            assert setting.tolist()==r["stance"]
            np.testing.assert_array_equal(play.initialization(setting),r["initial"])
            agent=play.player(ctrl,params,setting)
            reading,commands=audit.audit.reissue(r["log"],agent)
            assert commands==r["command"]
            assert json.loads(json.dumps(play.live.records.bank.pack(reading)))==r["reading"]
            drift=play.deflection(r["log"],reading)
            assert drift==r["measured_lateral"]
            ctrl.update(reading)
            stage.receive(drift,setting)
            assert r["retained"]==stage.save() and r["after"]==ctrl.save()
            u=np.vstack([np.zeros(3),np.asarray(commands)[:,1:4]])
            assert np.max(abs(u+setting))<=34 and np.max(abs(u))<=34
            v=np.diff(u[:1+r["end"]],axis=0)
            assert np.max(abs(v),initial=0)<=8
            assert np.max(abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))),initial=0)<=4
            assert not np.any(np.diff(u[r["end"]:],axis=0))
            for name,h in (("combined",.045),("combined50",.05),("small",.025)):
                assert play.lift.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)==r[name]
            checked+=len(commands)
    return checked


def stats(rows):
    report=audit.stats(rows)
    intro=np.array([r["initial"][-1] for r in rows])
    change=np.array([r["measured_lateral"] for r in rows if r["measured_lateral"] is not None])
    report.update(stance_updates=sum(r["trace"]!=r["retained"] for r in rows),
                  offset=np.percentile(intro[:,1],[0,25,50,75,100]).tolist(),
                  turn_samples=len(change),
                  apparent_after=float(np.abs(change[:,1]).mean()) if len(change) else None,
                  prep_s=np.mean([len(r["initial"])-1 for r in rows])/30.,
                  prep_counts=float(np.mean(np.linalg.norm(intro,axis=1))),
                  encounters_after_opening=sum(r["combined"]>0 and len(r["clearance"])>=3 for r in rows))
    return report


def compare(a,b):
    assert [(r["i"],r["j"]) for r in a]==[(r["i"],r["j"]) for r in b]
    g=np.asarray([r["i"] for r in a])
    out=dict(eligibility_gain=sum(x["active"] and not y["active"] for x,y in zip(a,b,strict=True)),
             eligibility_loss=sum(y["active"] and not x["active"] for x,y in zip(a,b,strict=True)))
    for field in ("combined","combined50"):
        x,y=[np.array([r[field] for r in samples]) for samples in (a,b)]
        changes=[]
        for k in audit.base.REACH:
            d=(x>=k).astype(int)-(y>=k).astype(int)
            rooms=[int(d[g==v].sum()) for v in np.unique(g)]
            changes.append(dict(gained=int((d>0).sum()),lost=int((d<0).sum()),
                           net=int(d.sum()),omitted=int(d.sum())-max(0,max(rooms)),rooms=rooms))
        out[field]=changes
    matched=[[x["early"],y["early"]] for x,y in zip(a,b,strict=True) if
             "early" in x and "early" in y and y["early"][0]>0 and abs(x["early"][0]/y["early"][0]-1.)<=.10]
    out.update(n=len(matched),early=audit.base.average(matched))
    return out


def summarize(data):
    groups=data["groups"]
    report={}
    for phase,keep in (("first",lambda j:j==0),("later",lambda j:j>0),("all",lambda _:True)):
        records={k:[r for r in rows if keep(r["j"])] for k,rows in groups.items()}
        scores={k:stats(rows) for k,rows in records.items()}
        pairs={k:compare(records["carry"],rows) for k,rows in records.items() if k!="carry"}
        report[phase]=dict(data=scores,pairs=pairs)
    return report


def run():
    t=process_time()
    fitted,params=app.weights()
    files={learned.OUT,play.bank.REPORT,learned.LOG,Path(__file__),
           *(Path(m.__file__) for m in (app,audit,audit.audit,audit.base,play,learned))}
    report={}
    cost=sum(json.loads(path.read_bytes())["cpu"] for path in (learned.OUT,play.bank.REPORT,learned.LOG))
    for mode in app.MODES:
        src=ROOT/(mode+".json.gz")
        d=delivery.read(src)
        files.add(src)
        assert delivery.pins(map(Path,d["pins"]))==d["pins"]
        reads=check(d,fitted,params)
        report[mode]=info=summarize(d)
        info["checked"]=reads
        cost+=d["cpu"]
        print(mode,reads,{k:r["combined"] for k,r in info["all"]["data"].items()},flush=True)
        print("pair exclusion",{k:r["combined"][1]["omitted"] for k,r in info["all"]["pairs"].items()},flush=True)
    new=report["novel"]["all"]["pairs"]
    desk=report["desk"]["all"]["pairs"]
    checks={}
    for k in ("legacy","frozen"):
        a,b,c=new[k]["combined"][:3]
        checks[k]=bool(b["net"]>=3 and b["omitted"]>0 and a["net"]>=0 and c["net"]>=0
                       and desk[k]["combined"][1]["net"]>0)
    print(checks)
    with OUT.open("x") as f:
        json.dump(dict(panels=report,checks=checks,pins=delivery.pins(files),
                       cpu=cost+process_time()-t),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
