"""CL1898. Reconstruct matched holds and offers over all six setups."""
import json
from pathlib import Path
from unittest.mock import patch

from . import aim_margin_render as exp, wider_table_score as prior
from .aim_margin_render import ROOT, pair, films, study
from .wider_table_score import sessions, replay, prev, live, old, bench, camera, observe, held

ROLES = ("normal","aim")
RESULT = ROOT/"results.json.gz"


def score(i,h,row,files,constants,fit,play,sim):
    f = exp.prior.path(i,h)
    files.append(f)
    a, = pair.read(f)
    s = exp.suggestion(i)
    changed = bool(s["change"])
    proof = None
    if changed:
        dest = exp.path(i,h)
        cost = dest.with_name("cost-"+dest.name.removesuffix(".gz"))
        files.extend([dest,cost])
        receipt = json.loads(cost.read_bytes())["receipts"][0]
        with exp.config(i,h):
            r,proof,_,state = old.verify(i,study.fresh.mode(i),files)
        assert not proof["removed"]
    else:
        r = a
    assert r["seed"]==row["seed"]==a["seed"]
    assert a["level"]==r["level"] and a["angle"]==r["angle"]
    out = dict(i=i,seed=r["seed"],proof=proof,aimed=s)
    if i>=24:
        assert r["level"] is None and not any(t["started"] for t in r["trace"])
        return out
    assert a["release_z"]==r["release_z"]
    ref = row[str(h)]
    record = ref
    if changed:
        with exp.config(i,h),patch.object(live,"study",study):
            p = old.mechanics(i,r,constants)
            record = live.issue(i,"online",r,p,state,fit,play,sim,replay.stop(r))
        obs = observe(r,record["switch"] is not None)
        record.update(height=r["release_z"],origin=r["prefix"]["origin"],visual=obs,
                      exposure=camera.simulation(obs,r,receipt),frame=held(r),params=p,state=state,
                      same_ready=a["prefix"]==r["prefix"])
    assert ref["frame"]==held(a)
    span = min(replay.stop(f)-k["onset"] if k["onset"] is not None else 0
               for f,k in ((a,ref),(r,record)))
    for k,f,data in zip(ROLES,(a,r),(ref,record),strict=True):
        out[k] = dict(data,matched=replay.verifier.motion(f,data["onset"]+span) if span else None)
    return out


def main():
    files = [*exp.inputs(),Path(__file__),Path(prev.__file__),Path(prior.__file__),
             Path(camera.__file__),*live.inputs()]
    data = pair.read(prev.RESULT)
    rows = {h:[] for h in exp.HEIGHTS}
    stats = {}
    with pair.runtime() as (play,sim):
        fit = bench.governor.screen.weights()
        constants = old.archive.sim.constants()
        for h in exp.HEIGHTS:
            for i,r in enumerate(data["rows"]+data["holds"]):
                rows[h].append(score(i,h,r,files,constants,fit,play,sim))
                print(h,i,pair.cpu(),flush=True)
            records = [{"0":r["normal"],"1":r["aim"]} for r in rows[h][:24]]
            with patch.object(prev,"ROLES",(0,1)):
                stats[h] = {name:prev.stats(records,i) for i,name in enumerate(ROLES)}
    cpu = sum(r["proof"]["cpu"] for group in rows.values() for r in group if r["proof"])
    sessions.base.write(RESULT,dict(rows=rows,stats=stats,generation=cpu,cpu=pair.cpu(),
                                    pins=films.src.pins(files)))


if __name__=="__main__":
    main()
