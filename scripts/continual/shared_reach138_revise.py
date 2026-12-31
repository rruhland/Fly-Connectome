"""Compare shared front motion with late corrections learned from nearby high trajectories."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import shared_reach138_pending as setup,shared_reach138_sensitivity as late
from . import shared_reach138_feedback as movement
from .shared_reach138_cases import ROOT,read,write,prior

base = setup.base
OUT = ROOT/"revise.json.gz"
SHIFT = np.array([0.,1.,0.,0.,0.,2.78])
OFFSETS = np.array([-.045,0.,.045,.09])


def residual(center,new):
    d = new-center
    d[:5] -= d[10]*center[5:10]
    return d


def adjusted(center,positive,negative,tape,f,limits,revision,bias):
    if revision is None:
        return tape
    k,dz = revision["k"],revision["dz"]-bias
    target = positive if dz>=0 else negative
    return movement.correct(tape,residual(center,target),f,center,k-4,abs(dz),limits)


def scenarios(r,source,choices,heights,limits):
    t = np.array(r["arrival"])
    updates = movement.update.Evidence(t)
    events = {}
    for j,x in enumerate(source["public"]["post"]):
        value = updates.read(j,x)
        if value is not None:
            lag,signal = value
            events[lag] = dict(k=j,dz=heights[lag].evaluate(signal))
    patterns = {}
    prefix = np.asarray(r["prefix"])
    for i in (1,2):
        z = choices[i]
        raw = base.servo.rates(z,t,np.array(r["ref"]),prefix[-1],limits)
        bias = OFFSETS[i]
        name = "upper" if i==2 else "nominal"
        patterns[name] = raw
        for lag in (2,4):
            revision = events.get(lag)
            patterns[name+str(lag)] = adjusted(z,choices[i+1],choices[i-1],raw,t,limits,revision,bias)
        if 4 in events:
            ideal = dict(k=events[4]["k"],dz=float(r["truth"][1]-t[1]))
            patterns[name+"ideal"] = adjusted(z,choices[i+1],choices[i-1],raw,t,limits,ideal,bias)
        else:
            patterns[name+"ideal"] = raw
    return patterns,events


def run():
    files = {Path(__file__),Path(setup.__file__),Path(late.__file__),Path(movement.__file__)}
    raw = read(setup.OUT,files)["rows"]
    pool = [r for r in raw if r["front"]]
    source = {r["key"]:r for r in read(setup.view.archive.OUT,files)["rows"]}
    heights = movement.update.load(files)
    result = []
    with prior.match.native(files) as court:
        _,solve = setup.arc.staff(files,court.limits)
        x,signs = [],[]
        for r in pool:
            for bias in OFFSETS:
                f = np.array(r["arrival"])+SHIFT*bias
                a,s = setup.model.keys(f,np.array(r["prefix"])[-1],np.array(r["ref"]),np.array(r["q"]),
                                        np.array(r["prev"]),court.limits[0],True)
                a[2] -= 4./60.
                x.append(a)
                signs.append(s)
        z = solve(np.array(x),.86)
        values = np.array([base.restore(v[1,:11],s) for v,s in zip(z,signs)]).reshape(len(pool),len(OFFSETS),11)
        for r,options in zip(pool,values):
            patterns,events = scenarios(r,source[r["key"]],options,heights,court.limits)
            tapes = np.array([np.vstack((r["prefix"],u)) for u in patterns.values()])
            grade = setup.model.probe.batch(court,setup.view.belief.flight.state(r,"cut"),tapes,files)
            outcomes = {}
            for i,label in enumerate(patterns):
                outcomes[label] = dict(won=bool(grade["legal"][i]),hit=bool(grade["approach"][i,18]==1))
                if outcomes[label]["hit"]:
                    outcomes[label].update(radius=grade["exit"][i,8],landing=grade["landing"][i,:2],
                                            departure=grade["exit"][i,2:5])
            result.append(dict(key=r["key"],index=r["index"],events=events,options=outcomes,values=options))
            if len(result)%40==0 or len(result)==len(pool):
                print(len(result),{k:sum(q["options"][k]["won"] for q in result) for k in outcomes},
                      process_time(),flush=True)
    write(OUT,files,rows=result,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
