"""CL1872. Independent reissuance and timing stress on all paired drops."""
from pathlib import Path
import numpy as np

from . import entry_repeat as trial, cycle_entry_score as replay, rebound_drive_score as compare
from .entry_repeat import sessions, motor, pair, old, films, ROOT

RESULT = ROOT/"results.json.gz"


def run(i,law,fit,constants,files,play,sim):
    data,states = [],[]
    proofs = []
    for k in ("landing","join"):
        if k=="join" and not trial.eligible(i):
            data.append(data[0])
            states.append(states[0])
            continue
        with trial.config(i,k,law):
            r,proof,_,state = old.verify(i,trial.fresh.mode(i),files)
        assert r["seed"]==trial.FIRST+i and not proof["removed"]
        data.append(r)
        proofs.append(proof)
        states.append(state)
    a,b = data
    np.testing.assert_array_equal(*states)
    change = replay.first(a,b)
    t = motor.entry(a)
    assert t==motor.entry(b) and (change is None or change>=t)
    row = dict(i=i,seed=a["seed"],entry=t,first=change,proofs=proofs)
    if i>=24:
        assert change is None
        for r in data:
            assert r["level"] is None and not any(t["started"] for t in r["trace"])
        return row
    with trial.config(i,"landing",law):
        p = old.mechanics(i,a,constants)
        end = min(map(replay.stop,data))
        for k,r in zip(("landing","join"),data,strict=True):
            row[k] = replay.reconstruct(i,r,k,p,states[0],law,fit,end,play,sim)
    return row


def main():
    files = [*trial.inputs(),Path(__file__),Path(compare.__file__),Path(replay.__file__),
             *(Path(m.__file__) for m in (old,replay.verifier,replay.verifier.quality,pair.common,pair.fit))]
    params = motor.weights(),motor.governor.screen.weights(),old.archive.sim.constants()
    records = []
    with pair.runtime() as (play,sim):
        for i in trial.SLOTS:
            records.append(run(i,*params,files,play,sim))
            print(i,pair.cpu(),flush=True)
    rows = records[:24]
    reports = {}
    for k in ("landing","join"):
        d = compare.summary(rows,k)
        tail = [r[k]["motion"]["tail"] for r in rows if all(
            r[z]["motion"] and r[z]["motion"]["tail_frames"]==15 for z in ("landing","join"))]
        d.update(full=replay.verifier.continuity([r[k] for r in rows],"motion"),
                 tail=[len(tail),np.mean(tail) if tail else None])
        reports[k] = d
    sessions.base.write(RESULT,dict(rows=rows,holds=records[24:],stats=reports,pins=films.src.pins(files),
                                    cpu=pair.cpu(),generation=sum(p["cpu"] for r in records for p in r["proofs"])))


if __name__=="__main__":
    main()
