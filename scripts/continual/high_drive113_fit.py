"""CL2113. Acquire a mirrored readout from archived native practice."""
from pathlib import Path
import sys
import numpy as np

from . import high_drive113_skill as skill, high_drive113_rate as rate
from .high_drive113_rate import ROOT, TRAIN, checked, save, match

OUT = ROOT/"imitation.json.gz"


def feature(r):
    return skill.cue(r["f"],r["ref"],r["packet"][0])


def encode(f,code):
    z = np.array(code)
    z[10] -= 60.*f[2]
    z[4] += skill.ROLL
    z[[0,4,5,9]] *= np.sign(f[0])
    return z


def estimate(x,y):
    return np.linalg.solve(x.T@x+np.diag([0.]+[2.]*(x.shape[1]-1)),x.T@y)


def run():
    files = {Path(__file__),ROOT/"ACQUISITION.md",Path(rate.__file__),Path(skill.__file__)}
    source = checked(TRAIN,files)["rows"]
    teacher = checked(rate.OUT,files)["rows"]
    rows,targets = [],[]
    for r,t in zip(source,teacher,strict=True):
        assert t["index"]==r["index"]
        if feature(r) is not None:
            rows.append(r)
            targets.append(encode(r["f"],t["results"][3]["code"]))
    x = np.array([feature(r) for r in rows])
    y = np.array(targets)
    groups = np.array([r["index"][0] for r in rows])
    weights = estimate(x,y)
    events = []
    with match.native(files) as court:
        for r,v,group in zip(rows,x,groups,strict=True):
            keep = groups!=group
            codes = skill.decode(r["f"],[v@weights,v@estimate(x[keep],y[keep])])
            trials = rate.pilot.batch(r,court,codes)
            events.append(dict(index=r["index"],trials=trials))
            print(r["index"],int(r["base"]["win"]),[int(u["grade"]["win"]) for u in trials],
                  np.round(trials[0]["grade"]["landing"],2),np.round(trials[0]["grade"]["exit"][2:5],2),
                  round(trials[0]["delta"],2),flush=True)
    for batch in zip(*(r["trials"] for r in events),strict=True):
        print({k:sum(r["grade"].get(k,r.get(k)) for r in batch)
               for k in ("win","saved","lost","hit","early")})
    save(OUT,files,rows=events,weights=weights.tolist())


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
