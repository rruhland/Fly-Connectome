"""Preparation and optical movement screening on isolated native historical approaches."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import shared_reach138 as live, shared_reach138_train as trainer
from . import shared_reach138_geometry as geometry,shared_reach138_flights as history
from .shared_reach138_cases import ROOT,read,write,prior


def approach(model,r,limits):
    early,prep = model
    p = r["public"]
    f = early.predict(p["visible"][:5],p["overhead"][:3])
    if f is None:
        raise ValueError("missing early observation")
    ref = np.array(r["ref"][0])
    actor = live.Ready(prep,f,limits,ref,p["last"])
    step,lo,hi = limits
    u = []
    for _ in range(r["pre"]):
        u.append(actor.issue(ref))
        ref = np.clip(ref+step*u[-1],lo,hi)
    return actor,f,np.array(u),ref


def stage(court,rows,model,skill):
    pool,failed = [],[]
    limits = court.limits
    for r in rows:
        actor,early,u,ref = approach(model,r,limits)
        cut,fault,q = court.advance(history.state(r,"start"),history.state(r,"cut"),u)
        if fault:
            failed.append(dict(key=r["key"],index=r["index"],reason=fault,front=actor.front))
            continue
        np.testing.assert_allclose(ref,cut["ref"][:5],atol=1.e-9,rtol=0.)
        prefix = []
        for _ in range(4):
            prefix.append(actor.issue(ref))
            ref = np.clip(ref+limits[0]*prefix[-1],*limits[1:])
        arrival = geometry.optical(r["public"],skill)
        x,pose,s = live.target(arrival,ref,actor.front)
        a = np.r_[x,pose,np.zeros(5),pose,np.zeros(5)]
        true = live.target(np.array(r["truth"]),ref,actor.front)
        z = np.r_[true[0],true[1],np.zeros(5),true[1],np.zeros(5)]
        pool.append(dict(index=r["index"],key=r["key"],old=r["won"],branch=r["branch"],
                   front=actor.front,early=early,goal=actor.goal,value=actor.value,
                   prefix=prefix,ref=ref,cut=cut,side=s,x=a,teacher=z,true_side=true[2],
                   arrival=arrival,truth=r["truth"]))
    return pool,failed


def grade(files,court,pool,codes):
    for j,r in enumerate(pool):
        tapes,options = [],{}
        for m,(value,loss) in codes[j].items():
            truth = m.startswith("oracle")
            side = r["true_side"] if truth else r["side"]
            f = r["truth"] if truth else r["arrival"]
            z = live.restore(value,side)
            tail = live.servo.rates(z,np.asarray(f),r["ref"],r["prefix"][-1],court.limits)
            tapes.append(np.vstack((r["prefix"],tail)))
            options[m] = dict(cost=loss,code=z)
        result = geometry.probe.batch(court,r["cut"],np.array(tapes),files)
        for i,trial in enumerate(options.values()):
            trial.update(hit=bool(result["approach"][i,18]==1),won=bool(result["legal"][i]))
            if trial["hit"]:
                trial.update(radius=result["exit"][i,8],landing=result["landing"][i,:2])
        r["options"] = options
        if j%75==74 or j==len(pool)-1:
            print(j+1,{k:sum(v["options"][k]["won"] for v in pool[:j+1]) for k in options},
                  process_time(),flush=True)


def teacher(files,limits,version,pool,banks):
    solve,_ = geometry.teacher(files,limits)
    codes = {}
    with np.load(ROOT/f"{version}.npz") as data:
        ideal = [live.Bank(data["x"+t],data["ideal"+t],data["ic"+t]) for t in ("0","1")]
    for front in (0,1):
        idx = [i for i,r in enumerate(pool) if r["front"]==front]
        if not idx:
            continue
        inputs = np.array([v for i in idx for v in (pool[i]["x"],pool[i]["teacher"])])
        output = solve(inputs,bool(front)).reshape(len(idx),2,2,12)
        for j,i in enumerate(idx):
            o = output[j]
            x = pool[i]["x"]
            codes[i] = dict(policy=(banks[front].read(x[:6],x[6:11]),None),
                            ideal=(ideal[front].read(x[:6],x[6:11]),None),
                            optical=(o[0,1,:11],o[0,1,11]),oracle=(o[1,1,:11],o[1,1,11]))
    return codes


def run(version):
    files = {Path(__file__),Path(trainer.__file__),Path(history.__file__),Path(geometry.__file__)}
    read(ROOT/f"{version}.json",files)
    early,prep,banks = live.load(files,version)
    skill = prior.live.load(files)
    rows = [r for r in history.practice(files) if r["index"][0]=="2095"]
    with prior.match.native(files) as court:
        pool,failed = stage(court,rows,(early,prep),skill)
        print("stage",len(pool),sum(v["front"] for v in pool),failed,process_time(),flush=True)
        codes = teacher(files,court.limits,version,pool,banks)
        grade(files,court,pool,codes)
    write(ROOT/f"{version}-pilot.json.gz",files,rows=pool,failed=failed,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run(sys.argv[1])
