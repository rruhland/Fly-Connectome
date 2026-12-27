"""CL1894. Compare coverage on matched, closed-loop camera films."""
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import wider_table as view, release_coverage_score as prev
from .release_coverage_score import old, bench, live, observe, sessions, replay, camera
from .wider_table import pair, prior, study, ROOT, films

ROLES = ("normal","wider")
RESULT = ROOT/"results.json.gz"


def held(r):
    frames = [m for m in r["detections"] if m["gate"]["read"]<=0]
    return dict(held=len(frames),visible=sum(bool(t["ball"]) for t in frames),
                both=sum(bool(t["ball"] and t["face"]) for t in frames))


def score(i,row,files,constants,fit,play,sim):
    a, = pair.read(prior.path(i,80))
    files.append(prior.path(i,80))
    with view.config(i):
        receipt = prev.collect(i,80,files)
        r,proof,_,state = old.verify(i,study.fresh.mode(i),files)
    assert not proof["removed"] and r["seed"]==row["seed"]==a["seed"]
    assert a["level"]==r["level"] and a["angle"]==r["angle"]
    out = dict(i=i,seed=r["seed"],proof=proof)
    if i>=24:
        assert r["level"] is None and not any(t["started"] for t in r["trace"])
        return out
    assert a["release_z"]==r["release_z"]
    with view.config(i),patch.object(live,"study",study):
        p = old.mechanics(i,r,constants)
        record = live.issue(i,"online",r,p,state,fit,play,sim,replay.stop(r))
    obs = observe(r,record["switch"] is not None)
    record.update(height=r["release_z"],origin=r["prefix"]["origin"],visual=obs,
                  exposure=camera.simulation(obs,r,receipt),frame=held(r),params=p,state=state,
                  same_ready=a["prefix"]==r["prefix"])
    ref = row["80"]
    assert ref["frame"]==held(a)
    span = min(replay.stop(f)-k["onset"] if k["onset"] is not None else 0
               for f,k in ((a,ref),(r,record)))
    for k,f,data in zip(ROLES,(a,r),(ref,record),strict=True):
        out[k] = dict(data,matched=replay.verifier.motion(f,data["onset"]+span) if span else None)
    return out


def main():
    files = [*view.inputs(),Path(__file__),Path(prev.__file__),Path(camera.__file__),*live.inputs()]
    data = pair.read(prev.RESULT)
    rows = []
    with pair.runtime() as (play,sim):
        fit = bench.governor.screen.weights()
        constants = old.archive.sim.constants()
        for i,r in enumerate(data["rows"]+data["holds"]):
            rows.append(score(i,r,files,constants,fit,play,sim))
            print(i,pair.cpu(),flush=True)
    records = [{"0":r["normal"],"1":r["wider"]} for r in rows[:24]]
    with patch.object(prev,"ROLES",(0,1)):
        stats = {name:prev.stats(records,i) for i,name in enumerate(ROLES)}
    cpu = sum(r["proof"]["cpu"] for r in rows)
    sessions.base.write(RESULT,dict(rows=rows[:24],holds=rows[24:],stats=stats,
                                    generation=cpu,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
