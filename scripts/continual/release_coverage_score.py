"""CL1891. Verify the full re-rendered height comparisons."""
from pathlib import Path
import json
import time
from unittest.mock import patch

import numpy as np
from . import release_coverage as exp, desk_deadline_clock as camera
from .release_coverage import study, pair, ROOT, energy, films
from .short_flight_score import old, bench, live, observe, sessions, replay

ROLES = (0,*exp.HEIGHTS)
RESULT = ROOT/"results.json.gz"


def collect(i,extra,files):
    f = exp.path(i,extra)
    cost = f.with_name("cost-"+f.name.removesuffix(".gz"))
    until = time.monotonic()+120
    while not cost.exists() or not cost.read_bytes().endswith(b"\n"):
        if time.monotonic()>until:
            raise FileNotFoundError(cost)
        time.sleep(.5)
    files.extend([f,cost])
    item = json.loads(cost.read_bytes())
    return item["receipts"][0]


def score(i,earlier,files,constants,fit,play,sim):
    trajectories,states,checked,exposure = {},{},{},{}
    for h in ROLES:
        exposure[h] = collect(i,h,files)
        if h==0:
            r, = pair.read(exp.path(i,h))
            if i<24:
                states[h] = np.array(earlier["state"])
        else:
            with exp.config(i,h):
                r,proof,_,state = old.verify(i,study.fresh.mode(i),files)
            assert not proof["removed"]
            checked[h],states[h] = proof,state
        assert r["seed"]==study.FIRST+i
        trajectories[h] = r
    a = trajectories[0]
    out = dict(seed=a["seed"],i=i,proofs=checked)
    assert all(v["level"]==a["level"] and v["angle"]==a["angle"] for v in trajectories.values())
    if i>=24:
        for r in trajectories.values():
            assert r["level"] is None and not any(t["started"] for t in r["trace"])
        return out
    assert earlier["seed"]==out["seed"]
    length = {}
    for h,r in trajectories.items():
        assert abs((r["release_z"]-a["release_z"])*1000-h)<1.e-6
        j = next((j for j,t in enumerate(r["trace"][16:]) if t["started"]),None)
        length[h] = replay.stop(r)-j if j is not None else 0
    span = min(length.values())
    out.update(level=a["level"],matched=span)
    for h,r in trajectories.items():
        if h==0:
            p = np.array(earlier["params"])
            record = earlier["online"]
        else:
            with exp.config(i,h),patch.object(live,"study",study):
                p = old.mechanics(i,r,constants)
                record = live.issue(i,"online",r,p,states[h],fit,play,sim,replay.stop(r))
        obs = observe(r,record["switch"] is not None)
        frames = [m for m in r["detections"] if m["gate"]["read"]<=0]
        feature = dict(held=len(frames),visible=sum(bool(t["ball"]) for t in frames),
                       both=sum(bool(t["ball"] and t["face"]) for t in frames))
        record.update(matched=replay.verifier.motion(r,record["onset"]+span) if span else None,
                      height=r["release_z"],origin=r["prefix"]["origin"],visual=obs,
                      exposure=camera.simulation(obs,r,exposure[h]),frame=feature,
                      params=p,state=states[h],same_ready=a["prefix"]==r["prefix"])
        out[str(h)] = record
    return out


def stats(rows,h):
    part = [r[str(h)] for r in rows]
    n = np.array([r["n"] for r in part])
    ref = np.array([r["0"]["n"] for r in rows])
    v = n-ref
    tail = [r[str(h)]["motion"]["tail"] for r in rows if all(
        r[str(k)]["motion"] and r[str(k)]["motion"]["tail_frames"]==15 for k in ROLES)]
    contacts = [r["contacts"][0] for r in part if r["contacts"]]
    return dict(n=n.sum(),median=np.median(n),reach=(n[:,None]>=np.arange(1,9)).sum(0),
                delta=v,gains=v.clip(min=0).sum(),losses=-v.clip(max=0).sum(),
                omit=v.sum()-v.reshape(-1,4).sum(1).max(),lost=[((ref>=k)&(n<k)).sum() for k in (1,2)],
                activated=sum(r["onset"] is not None for r in part),
                **{j:sum(r[j] for r in part) for j in ("high","floor","strong","active","rises","same_ready")},
                windows=camera.summary([r["exposure"] for r in part],"kept"),
                matched=replay.verifier.continuity(part,"matched"),motion=replay.verifier.continuity(part,"motion"),
                tail=[len(tail),np.mean(tail) if tail else None],
                first={k:camera.quad([c[k] for c in contacts]) for k in ("rise","speed","time")})


def main():
    files = [*exp.inputs(),Path(__file__),Path(exp.__file__),Path(camera.__file__),*live.inputs(),
             Path(energy.prior.__file__)]
    data = pair.read(energy.prior.RESULT)
    records = []
    with pair.runtime() as (play,sim):
        fit = bench.governor.screen.weights()
        constants = old.archive.sim.constants()
        for i,row in enumerate(data["rows"]+data["holds"]):
            result = score(i,row,files,constants,fit,play,sim)
            records.append(result)
            print(i,pair.cpu(),flush=True)
    groups = {str(h):stats(records[:24],h) for h in ROLES}
    cpu = sum(m["cpu"] for r in records for m in r["proofs"].values())
    sessions.base.write(RESULT,dict(rows=records[:24],holds=records[24:],stats=groups,
                                    cpu=pair.cpu(),generation=cpu,pins=films.src.pins(files)))


if __name__=="__main__":
    main()
