"""CL1902. Independently verify each history and replay the material switch."""
from pathlib import Path
from unittest.mock import patch
import time
import numpy as np

from . import repeat_damping as exp, repeat_damping_memory as actor
from . import reversal_margin_replay as previous, reversal_margin_score as grade, arc_balance
from . import short_flight_score as source, motion_alternative, setup_generalization_score as earlier
from .repeat_damping import LAWS, ROOT, pair, study, sessions, films

RESULT = ROOT/"results.json.gz"
SETS = ("constant","speed","constant_first","speed_first")


def inputs():
    return [*exp.inputs(),Path(__file__),*source.live.inputs(),Path(exp.__file__),
            *(Path(m.__file__) for m in (actor,previous,previous.model,previous.earlier,
                  previous.earlier.policy,grade,grade.previous,arc_balance,arc_balance.arc,
                  source,motion_alternative,earlier,earlier.mechanical))]


def prepare(i,law,files,constants,fit):
    f = exp.path(i,law).with_name(f"impulse-{i}.json.gz")
    end = time.monotonic()+150
    while not f.exists():
        if time.monotonic()>end:
            raise FileNotFoundError(f)
        time.sleep(1.)
    files.append(f)
    hits = pair.read(f)["impulses"]
    with exp.config(i,law):
        r,proof,_,state = source.old.verify(i,exp.fresh.mode(i),files)
        assert not proof["removed"] and r["seed"]==exp.FIRST+i
        assert len(hits)==len(r["contacts"])
        settings = pair.fit.law.calibration(law,.62,2.,0.)
        for t in hits:
            actual = exp.physics.material.apparent(settings,t["closing"],t["radius"])
            assert abs(t["coefficient"]-actual)<1.e-10
        if i>=24:
            assert r["level"] is None and not any(t["started"] for t in r["trace"])
            return r,None,proof,None
        p = source.old.mechanics(i,r,constants)
        e = source.bench.prepare(i,r,p,state,study.law("online"),fit)
        e["setup"] = settings
    v = previous.sample(r,law,i)
    v.update(history=i//6,impulses=hits,state=state,params=p)
    return r,e,proof,v


def matched(a,b):
    assert a["prefix"]==b["prefix"] and a["release_z"]==b["release_z"]
    if a["level"] is None:
        return
    x,y = (r["contacts"][0] for r in (a,b))
    for k in ("radius","speed","time","z"):
        assert abs(x[k]-y[k])<1.e-10
    for s,t in zip(a["trace"],b["trace"],strict=True):
        if s["obs"]["now"]>=x["time"]:
            break
        for k in ("obs","issued","started","encoder"):
            assert s[k]==t[k]


def law_index(name,i):
    return int(name.startswith("speed")) ^ int(name.endswith("first") and i%6 in (2,3))


def run():
    files,proofs = inputs(),[]
    rows = {k:[] for k in SETS}
    constants = source.old.archive.sim.constants()
    fit = source.bench.governor.screen.weights()
    with pair.runtime() as (play,sim),patch.object(previous,"ROLES",actor.ROLES):
        for i in range(26):
            if i%6==0:
                memory = {k:actor.Correction() for k in SETS}
            pairings = [prepare(i,k,files,constants,fit) for k in LAWS]
            matched(*(t[0] for t in pairings))
            proofs.append([t[2] for t in pairings])
            if i>=24:
                continue
            for j,name in enumerate(SETS):
                r,e,_,v = pairings[law_index(name,i)]
                forecast = memory[name].before(v["cue"],memory[SETS[j^1]])
                rec = previous.grade(dict(v,forecast=forecast),r,e,None,play,sim)
                rows[name].append(rec)
            for k in SETS:
                ref = rows[k][-1]
                memory[k].observe(ref["cue"],ref["lesson"])
            print(i,pair.cpu(),flush=True)
    sessions.base.write(RESULT,dict(rows=rows,proofs=proofs,pins=films.src.pins(files),
                        generation=sum(t["cpu"] for row in proofs for t in row),cpu=pair.cpu()))


if __name__=="__main__":
    run()
