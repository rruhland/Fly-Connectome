"""Offline acquisition of a preparation shared over uncertain replies and a movement prior."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import shared_reach138 as live, shared_reach138_apprentice as teaching
from . import shared_reach138_geometry as geometry, shared_reach138_flights as history
from .shared_reach138_cases import ROOT,read,write

TRAIN = ROOT/"prepare.json.gz"


def proposals(data,rows):
    by_key = [{r["key"]:r for r in data["rows"] if r["front"]==f} for f in (False,True)]
    assert len(rows)==len(by_key[0])==len(by_key[1])
    keys,pose,score,advantage = [],[[],[]],[[],[]],[]
    # Positive velocity is slower on the shoulder / elbow joints. Centring the
    # possible arrivals in the actual signed velocity range makes the posture
    # usable for more than the expected optical event.
    cap = np.array([[.043,.047,.053,.046,.043],[.043,.022,.026,.032,.043]])
    for r in rows:
        k = r["key"]
        a = np.asarray(by_key[0][k]["early"])
        side = live.direction(a)
        keys.append(np.r_[live.mirror(a),side*r["ref"][0][0]])
        grade = []
        for p in (0,1):
            row = by_key[p][k]
            goal = np.array(row["goal"])
            if row["fault"]:
                score[p].append(.08)
                grade.append(0.)
                pose[p].append(live.servo.wide.reflect(goal,side))
                continue
            outcomes = row["options"]
            code = np.array(outcomes[3]["code"])
            reserve = np.clip(row["truth"][2]*60.-8.5+code[10],1.,26.)
            arrival = code[:5]-3.5*code[5:10]+.5*reserve*(cap[0]-cap[1])
            center = goal+.48*np.clip(arrival-goal,-.42,.42)
            value = np.array([int(t["legal"]) for t in outcomes])
            grade.append(np.average(value,weights=[.5,.8,1.,1.,1.,1.6]))
            w = .06+.94/(1.+outcomes[3]["cost"]/25.)
            score[p].append(w)
            pose[p].append(live.servo.wide.reflect(center,side))
        advantage.append(grade[1]-grade[0])
    return live.Prepare(*map(np.array,(keys,advantage,pose,score)))


def prepare():
    files = {Path(__file__),Path(live.__file__),Path(history.__file__)}
    data = read(teaching.OUT,files)
    rows = [r for r in history.practice(files) if live.forecast.acquired(r)]
    skill = proposals(data,rows)
    write(TRAIN,files,model=vars(skill),limits=data["limits"],cpu=process_time())
    print("trained",len(rows),process_time(),flush=True)


def prior(files):
    data = read(TRAIN,files)
    return live.Prepare(**{k:np.array(v) for k,v in data["model"].items()}),np.array(data["limits"])


def inputs(ready,rows,limits,teacher):
    # Use the withheld earlier prediction for preparation. Rear has a smooth
    # branch around the centre, while front depends on the committed pan side.
    refs = []
    early = [np.array(r["early"]) for r in teacher if not r["front"]]
    by_key = {r["key"]:r for r in teacher if not r["front"]}
    assert len(rows)==len(early)==len(by_key)
    for i,r in enumerate(rows):
        p = r["public"]
        example = by_key[r["key"]]
        if example["fault"]:
            continue
        a = np.array(example["early"])
        dist = np.r_[live.mirror(a),r["ref"][0][0]*live.direction(a)]
        for front in (False,True):
            if front and (abs(a[0])<.070 or (a[1]>1.11 and ready.utility(dist)<-.06)):
                continue
            goal = live.servo.wide.reflect(ready.posture(dist,front),live.direction(a))
            u = geometry.test.settle(r["ref"][0],goal,p["last"],r["pre"]+4,limits)
            ref = r["ref"][0]+np.sum(u,0)*limits[0]
            refs.append(dict(front=front,ref=ref,f=example["optical"],truth=example["truth"],
                             last=u[-1],key=r["key"]))
    return refs


def labels(examples,rng,front,n,limits):
    targets = []
    for row in examples:
        if row["front"]!=front:
            continue
        for i in range(n):
            xp = np.asarray(row["ref"])
            f = np.asarray(row["truth"] if i%2 else row["f"])
            if i>=2:
                delta = rng.normal(size=6)*[.041,.026,.019,.22,.26,.26]
                delta[4] += 6.*delta[2]
                f = f+delta
                xp = xp+rng.normal(size=5)*[.05,.04,.05,.05,.05]
            a,q,side = live.target(f,xp,front)
            targets.append(np.r_[a,q,np.zeros(5),q,np.zeros(5)])
    return np.array(targets)


def acquire(version):
    files = {Path(__file__),Path(live.__file__),Path(history.__file__),Path(geometry.__file__)}
    ready,limits = prior(files)
    teacher = read(teaching.OUT,files)["rows"]
    rows = [r for r in history.practice(files) if live.forecast.acquired(r)]
    raw = inputs(ready,rows,limits,teacher)
    model,_ = geometry.teacher(files,limits)
    rng = np.random.default_rng(2138002)
    n = {"first":7,"dense":28}[version]
    save = dict(vars(ready))
    results = {}
    for p in (0,1):
        x = labels(raw,rng,bool(p),n,limits)
        print(version,p,len(x),process_time(),flush=True)
        output = model(x,bool(p))
        t = str(p)
        key = x[:,:11]
        save.update({"x"+t:key,"z"+t:output[:,1,:11],"c"+t:output[:,1,11],
                     "ideal"+t:output[:,0,:11],"ic"+t:output[:,0,11]})
        results[t] = dict(examples=len(key),loss=np.quantile(output[:,:,11],[.1,.5,.9,.99],axis=0))
        print(results[t],process_time(),flush=True)
    bank = ROOT/f"{version}.npz"
    with bank.open("xb") as stream:
        np.savez_compressed(stream,**save)
    write(ROOT/f"{version}.json",files|{bank},stats=results,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    if sys.argv[1]=="prepare":
        prepare()
    else:
        acquire(sys.argv[1])
