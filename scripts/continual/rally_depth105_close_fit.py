"""CL2105. Learn the velocity basis from paired native corrections."""
import sys
from pathlib import Path

import numpy as np

from . import rally_depth105_teacher as teacher, rally_depth105_close as close
from .rally_depth105_teacher import ROOT, fit, save, checked

OUT = ROOT/"closure.json.gz"


def probes():
    rng = np.random.default_rng(210501)
    raw = rng.uniform(size=(180,6))
    d = np.zeros((len(raw),15))
    d[:,1:3] = -(raw[:,:2]*.42+.07)
    d[:,3] = raw[:,2]*.65-.15
    d[:,6:8] = raw[:,3:5]*.55-.15
    d[:,8] = raw[:,5]*.48-.10
    d[:,13] = rng.uniform(-.24,.15,len(raw))
    # A family of roll-neutral motions withholding the proximal joints.
    grid = np.zeros((55,15))
    grid[:,1:3] = [-.36,-.16]
    grid[:,3] = np.repeat(np.linspace(-.1,.42,11),5)
    grid[:,6:8] = [.14,.09]
    grid[:,8] = .22
    grid[:,13] = np.tile(np.linspace(-.16,.16,5),11)
    return np.vstack((np.zeros(15),d,grid))


def tapes(row, fields, court):
    u = np.tile(np.array(row["base"]["tape"]),(len(fields),1,1))
    a = row["k"]
    for trial,mode in zip(u,fields,strict=True):
        tail = close.pulse(row["f"],row["x"],mode,a,court.limits[0])
        n = min(len(tail),len(trial)-a)
        trial[a:a+n] += tail[:n]
    return np.clip(u,-.8,.8)


def evaluate(court,match,cases,fields,heights):
    records = []
    for row in cases:
        movements = tapes(row,fields,court)
        out = court.run(row["state"],{i:match.env.fixed(u) for i,u in enumerate(movements)},heights=heights)
        records.append([r["grades"] for r in out.values()])
    return records


def order(records, fields):
    def rank(j):
        cols = [r[j] for r in records]
        grades = [g[0] for g in cols]
        speeds = np.array([g["exit"][2:5] for g in grades])
        radius = max(g["exit"][8]*1000 if g["hit"] else 100 for g in grades)
        error = max(np.linalg.norm(speeds-[0,3.9,3.2],axis=1))
        return (-sum(g["win"] for g in grades), -sum(all(z["win"] for z in g) for g in cols),
                -sum(sum(z["win"] for z in g) for g in cols),
                error*5+radius+np.linalg.norm(fields[j]))
    return sorted(range(len(fields)),key=rank)


def run():
    from . import rival_symmetry_match as match
    files = {Path(__file__), Path(close.__file__), ROOT/"CLOSURE.md"}
    checked(teacher.PRACTICE,files)
    risk = checked(fit.DETAILS,files)
    eligible = {tuple(r["index"]) for r in risk["rows"] if r["prediction"] >= 44. and r["f"][2] > .48}
    cases = [r for r in fit.cases(files) if tuple(r["index"]) in eligible]
    assert len(cases) == 2
    fields = probes()
    runs = []
    rng = np.random.default_rng(210502)
    with match.native(files) as court:
        for cycle in range(4):
            results = evaluate(court,match,cases,fields,(0.,) if cycle < 3 else (0.,-2.,2.))
            rank = order(results,fields)
            best = rank[0]
            runs.append(dict(fields=fields, results=results,best=best))
            wins = np.array([[g[0]["win"] for g in s] for s in results])
            print(cycle, wins.sum(1), wins.all(0).sum(), round(match.env.cpu(),1),flush=True)
            print(np.round(fields[best],2),[np.round(r[best][0]["exit"][2:5],2) for r in results],flush=True)
            elite = fields[rank[:12]]
            width = np.array([.03,.09,.08,.07,.03,.04,.12,.1,.1,.04,.0,.0,.0,.05,.0])
            fields = np.vstack((elite, np.clip(np.repeat(elite, 10 if cycle < 2 else 2,axis=0)
                     +rng.standard_normal((120 if cycle < 2 else 24,15))*width*(.7**cycle),-.67,.67)))
        save(OUT,files,runs=runs,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()
