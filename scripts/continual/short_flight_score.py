"""CL1884. Exact motion and visual timing from the short challenge."""
from pathlib import Path
from unittest.mock import patch
import time
import numpy as np

from . import short_flight as study
from .short_flight import old as adapter, timing, pair, films, sessions, ROOT, ROLES
from .depth_rescue_score import bench, old, replay

RESULT = ROOT/"results.json.gz"
live = timing.live


def shift(series):
    s = list(timing.data.obs.observations(series.frames))
    by_stamp = {x.stamp:series.x[x.slot] for x in s}
    low = timing.data.obs.labels(series.frames,True)
    if len(low)!=2:
        return None
    a,b = [by_stamp[t] for t,_ in low]
    return b-a


def observe(r,entry):
    observed = timing.timing(r,entry)
    observed["drift"] = shift(timing.data.simulation(r["detections"]))
    return observed


def verify(i,files,constants,fit,play,sim):
    states,records,receipts = [],{},{}
    for k in ROLES:
        with study.config(i,k):
            r,proof,_,state = old.verify(i,study.fresh.mode(i),files)
        assert not proof["removed"] and r["seed"]==study.FIRST+i
        records[k],receipts[k] = r,proof
        states.append(state)
    np.testing.assert_array_equal(*states)
    a,b = records.values()
    first = {k:replay.first(a,r) for k,r in records.items()}
    row = dict(i=i,seed=a["seed"],first=first,receipts=receipts)
    if i>=24:
        assert first["fixed"] is None
        for r in records.values():
            assert r["level"] is None and not any(t["started"] for t in r["trace"])
        return row
    with study.config(i,"online"),patch.object(live,"study",study):
        p = old.mechanics(i,a,constants)
        end = min(map(replay.stop,records.values()))
        for k,r in records.items():
            row[k] = live.issue(i,k,r,p,states[0],fit,play,sim,end)
    visual = observe(a,row["online"]["switch"] is not None)
    visual["fixed"] = timing.changes(a,b)
    row.update(visual=visual,params=p,state=states[0],level=a["level"])
    return row


def optics(rows):
    stats = timing.summary(rows,"kept",40)
    kept = [r for r in rows if r["drift"] is not None]
    stats.update(first=timing.quad([r["kept"]["lows"][0][0]-40 for r in kept]),
                 drift=timing.quad([r["drift"] for r in kept]),
                 positive=sum(r["drift"]>0 for r in kept))
    if "actual" in rows[0]:
        eligible = [r for r in kept if len(r["actual"])>=2]
        stats.update(actual_lead=timing.quad([r["actual"][1]-r["kept"]["lows"][0][1] for r in eligible]),
                     outside=sum(max(abs(r["actual"][j]-r["kept"]["lows"][j][0]+40)
                                     for j in range(2))>50 for r in eligible))
    return stats


def main():
    files = [*study.inputs(),Path(__file__),Path(timing.__file__),*live.inputs()]
    pins = {}
    desk = [dict(timing.observed(i,s),drift=shift(s)) for i,s in timing.data.desk(pins)]
    params = old.archive.sim.constants(),bench.governor.screen.weights()
    results = []
    with pair.runtime() as (play,sim):
        for i in range(28):
            f = ROOT/"fixed"/f"cost-{study.fresh.mode(i)}-{i}.json"
            until = time.monotonic()+100
            while not f.exists() or not f.read_bytes().endswith(b"\n"):
                if time.monotonic()>until:
                    raise FileNotFoundError(f)
                time.sleep(.5)
            results.append(verify(i,files,*params,play,sim))
            print(i,pair.cpu(),flush=True)
    rows = results[:24]
    visual = [r["visual"] for r in rows]
    generation = sum(p["cpu"] for r in results for p in r["receipts"].values())
    with patch.object(live,"ROLES",ROLES):
        stats = {k:live.stats(rows,k) for k in ROLES}
    sessions.base.write(RESULT,dict(rows=rows,holds=results[24:],stats=stats,cpu=pair.cpu(),generation=generation,
                                    optics=optics(visual),desk=optics(desk),
                                    changes=timing.compare(visual,"fixed",desk),pins=films.src.pins(files)|pins))


if __name__=="__main__":
    main()
