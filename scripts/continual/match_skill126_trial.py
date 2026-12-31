"""Paired actions and shifted-height verification of a historical native approach."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import match_skill126 as motor
from . import match_skill126_cases as archive
from . import rival_floor_shadow as shadow
from .match_skill126_cases import match, live, ROOT, read, write, PRACTICE

PILOT = ROOT/"pilot.json.gz"
DEV = ROOT/"development.json.gz"
FIT = ROOT/"timed.json"


def actor(stroke, p, prior):
    def issue(k, q, ref):
        if k >= 46:
            return np.zeros(5)
        return stroke.step(p["x"][k] if k <= 4 else None,q,ref,prior[k])
    return issue


def sample(court, prior, models, case, *, geometry=False):
    row, state, tape, obs = case
    p = row["public"]
    args = (prior,court.limits,p["f"],p["prev"],p["last"])
    trials = {k: motor.Stroke(model,*args) for k, model in models.items()}
    wide = live.motor.Stroke(prior.banks,prior.eye,prior.lag,prior.body,*args[1:],late=True)
    actors = {"old":match.env.fixed(tape),"wide":actor(wide,p,tape),
              **{k:actor(s,p,tape) for k,s in trials.items()}}
    results = court.run(state, actors)
    if geometry:
        shadow.measure(court,state,results,46)
    nominal = results["old"]["grades"][0]
    assert (nominal["hit"],nominal["win"]) == (row["hit"],row["won"]),row["index"]
    for name,r in results.items():
        np.testing.assert_array_equal(r["tape"][:4],tape[:4])
        np.testing.assert_allclose(r["q"][:5],[o[2][:5] for o in obs[:5]],rtol=0.,atol=1.e-7)
        if name in trials:
            r["info"] = trials[name].info
            assert r["info"]
        if name == "wide":
            r["info"] = dict(cost=live.estimate(prior.banks[int(wide.front)],wide.reads[0][1]),
                             limit=prior.limits[int(wide.front)])
    row["options"] = results
    return row


def totals(rows):
    for b in ("rejoin", "wait", None):
        pool = [r for r in rows if not b or r["branch"]==b]
        if pool:
            def summary(name):
                g = [r["options"][name]["grades"] for r in pool]
                return [sum(y[0]["win"] for y in g),sum(all(t["win"] for t in y) for y in g),
                        sum(y[0]["hit"] for y in g)]
            print(b,len(pool), {k:summary(k) for k in pool[0]["options"]},round(process_time(),1),flush=True)


def run(pilot):
    files = {Path(__file__), Path(shadow.__file__)}
    read(FIT,files)
    acquired = read(PRACTICE,files)
    seen = {s["key"] for s in acquired["rows"]}
    prior = live.load(files)
    models = {k:motor.load(files,k) for k in ("timed","center")}
    rows = []
    if not pilot:
        first = read(PILOT,files)
        seen.update(s["key"] for s in first["rows"])
        rows += first["rows"]
    cases = archive.source(archive.PILOT if pilot else archive.DEVELOP, files, seen)
    with match.native(files) as court:
        for i,case in enumerate(cases,1):
            row = sample(court,prior,models,case)
            rows.append(row)
            if not i%50:
                totals(rows)
        limits = court.limits
    totals(rows)
    write(PILOT if pilot else DEV,files,rows=rows,limits=limits,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(9000)
    assert sys.argv[1] in ("pilot","development")
    run(sys.argv[1]=="pilot")
