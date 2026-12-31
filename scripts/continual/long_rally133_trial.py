"""CL2133. Local forks reissued at the public cue with matched controls."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import long_rally133 as motor, long_rally133_cases as source
from .long_rally133_cases import live,match,read,write,ROOT,TRAIN,K
from . import rival_floor_shadow as shadow


def actor(play,p,old):
    def issue(k,q,ref):
        if k>=46:
            return np.zeros(5)
        return play.step(p["x"][k] if k<=K else None,q,ref,old[k])
    return issue


def trial(court,skilled,banks,case,geometry=False):
    row,state,old,obs = case
    p = row["public"]
    trials = {k:motor.Player(bank,skilled,court.limits,p["f"],p["prev"],p["last"])
              for k,bank in banks.items()}
    actors = {k:actor(play,p,old) for k,play in trials.items()}
    outcomes = court.run(state,dict(old=match.env.fixed(old),**actors))
    if geometry:
        shadow.measure(court,state,outcomes,46)
    first = outcomes["old"]
    nominal = first["grades"][0]
    assert (nominal["win"],nominal["hit"])==(row["won"],row["hit"]),row["index"]
    for k,v in outcomes.items():
        np.testing.assert_array_equal(v["tape"][:K],old[:K])
        np.testing.assert_allclose(v["q"][:K+1],[o[2][:5] for o in obs[:K+1]],atol=1.e-7,rtol=0.)
        if k in trials:
            v["info"] = trials[k].info
            assert v["info"]
        v["q"] = v["q"][:46]
    return dict(row,options=outcomes)


def report(rows,detail=True):
    groups = sorted(set(s["branch"] for s in rows)) if detail else []
    for b in groups+[None]:
        pool = [s for s in rows if not b or s["branch"]==b]
        def count(k):
            g = [s["options"][k]["grades"] for s in pool]
            return [sum(y[0]["win"] for y in g),sum(all(z["win"] for z in y) for y in g),
                    sum(y[0]["hit"] for y in g),sum(y[0]["win"] and not s["won"] for y,s in zip(g,pool)),
                    sum(not y[0]["win"] and s["won"] for y,s in zip(g,pool))]
        print(b,len(pool),{k:count(k) for k in rows[0]["options"]},round(process_time(),2),flush=True)


def run(stage,name):
    files = {Path(__file__),Path(shadow.__file__)}
    read(ROOT/f"{name}.json",files)
    seen = {s["key"] for s in read(TRAIN,files)["rows"]}
    skilled = live.load(files)
    banks = {k:motor.load(files,name,k=="delivered") for k in ("direct","delivered")}
    groups = {"pilot":source.FIRST,"develop":source.DEV}[stage]
    if stage=="develop":
        seen.update(s["key"] for s in read(ROOT/f"{name}-pilot.json.gz",files)["rows"])
    rows = []
    with match.native(files) as court:
        for j,case in enumerate(source.cases(groups,files,seen)):
            rows.append(trial(court,skilled,banks,case))
            if len(rows)%50==0:
                report(rows,False)
    report(rows)
    write(ROOT/f"{name}-{stage}.json.gz",files,rows=rows,limits=court.limits,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run(*sys.argv[1:])
