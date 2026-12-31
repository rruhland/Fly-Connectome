"""CL1943. Offline CL1908 rate reissue on unchanged camera and activation logs."""
from collections import defaultdict
from unittest.mock import patch
import gzip
import json
from pathlib import Path

import numpy as np

from . import descent_origin_lesson as calibrated, descent_origin_score as grade
from .descent_origin import ROLES, phases

ROOT = grade.ROOT
RESULT = ROOT/"movement.json.gz"
KEYS = (*ROLES, "prior", "wrong_prior")


def clocks(forecast, offset):
    if not forecast:
        return dict.fromkeys(KEYS,0.)
    h = forecast["phases"]["base"]
    times = forecast["estimates"]
    out = phases(h,times)
    for k,sign in (("prior",1),("wrong_prior",-1)):
        out[k] = phases(h,dict(times,wrist=times["wrist"]+sign*offset))["wrist"]
    return out


def measure(panel, law, i, film, e, ref, weights, clocks, play, sim):
    from . import impact_coverage_score as legacy
    p, = e["p"]
    start,stop = e["r"]["start"],e["stop"]
    assert clocks["base"] == e["horizon"]
    x = np.vstack([legacy.prior.actor.rates(e["x"],h,weights[None]) for h in clocks.values()])
    u,q,slots = legacy.train.grade.evaluate(e,film,x,play,sim)
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_array_equal(slots[0]["shifts"],ref["shifts"])
    np.testing.assert_allclose(q[0],[r["measured"][1:4] for r in film["trace"][16:]],atol=1e-8,rtol=0)
    hits = sim(p,u[:1],e["setup"])[0]
    np.testing.assert_allclose(hits[hits[:,3]>0,:5],np.array(ref["hits"]).reshape(-1,5),atol=1e-7,rtol=0)
    low,high = legacy.pair.common.grade(sim,e,u)
    np.testing.assert_array_equal(high[:,0],ref["upper"])
    for j,s in enumerate(slots):
        np.testing.assert_array_equal(low[:,j],s["shifts"])
        s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
        s.update(upper=high[:,j], first_write=False, before_first=False, before_second=False,
                 complete=None,issue_at=None,pitch=u[j,:,1:4].astype(int))
        if start is None:
            assert s["first"] is None and s["n"]==0
            continue
        if s["first"] is not None:
            idx = s["first"]-1
            assert idx >= start
            at = film["trace"][16+idx]["obs"]["now"]
            assert abs(at-(idx+1)/30)<1.e-8
            s.update(first_write=(idx==start),issue_at=at)
            for n,k in enumerate(("before_first","before_second")):
                if min(len(s["hits"]),len(slots[0]["hits"]))>n:
                    s[k] = at<min(s["hits"][n,3],slots[0]["hits"][n,3])
        if stop < len(u[j]):
            tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
            measured = legacy.motion_alternative.measured(p,tape)
            np.testing.assert_allclose(measured[:len(q[j]),1:4],q[j],atol=1.e-8,rtol=0.)
            s["complete"] = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0),axis=1).sum()
    return dict(panel=panel,law=law,i=i,seed=film["seed"],phases=clocks,start=start,stop=stop,
                **dict(zip(KEYS,slots,strict=True)))


def summarize(rows,k):
    from . import impact_coverage_score as legacy
    s = legacy.train.grade.stats(rows,k)
    groups = defaultdict(int)
    for r in rows:
        groups[f"{r['panel']}-{r['i']//6}"] += int(r[k]["n"])-int(r["base"]["n"])
    tails = [r[k]["complete"] for r in rows if r[k]["complete"] is not None]
    s.update(groups=groups,omit=sum(groups.values())-max(groups.values()),
             complete=[len(tails),np.mean(tails) if tails else None],
             first_release=sum(r[k]["n"] for r in rows if r["i"]%6==0),
             **{field:sum(r[k][field] for r in rows) for field in ("first_write","before_first","before_second")})
    return s


def serial(x):
    if isinstance(x,(np.generic,np.ndarray)):
        return x.tolist()
    raise TypeError(type(x))


def run():
    from . import impact_coverage_score as src, switch_evidence
    assert grade.digest(grade.PLAN)==grade.LOCK and grade.digest(calibrated.PLAN)==calibrated.LOCK
    model = src.prior.fitpath("rehearsal")
    paths = [grade.PLAN,grade.TIMING,grade.GRAVITY,calibrated.PLAN,calibrated.RESULT,Path(__file__),model,
             Path("scripts/continual/drive_loop.cpp"), src.pair.run.BASE,
             *(Path(m.__file__) for m in (src,switch_evidence,src.weak,src.strong,src.prior,src.prior.actor,
                 src.train.grade,src.train.source.bench,src.motion_alternative,src.pair,src.pair.common,
                 src.pair.fit.law,src.pair.fit.motor,src.pair.run,src.train.grade.prior.verifier.quality,
                 grade,calibrated,grade.eye))]
    w = np.asarray(src.pair.read(model)["w"])
    offset = json.loads(calibrated.RESULT.read_text())["prior"]["wrist"]
    gravity = -json.loads(grade.GRAVITY.read_text())["symmetric"][0][3]
    timing = {r["seed"]:r["forecast"] for r in json.loads(grade.TIMING.read_text())["rows"]}
    def batches():
        yield "weak",src.weak
        yield "regular",src.strong
        with switch_evidence.active(),patch.object(src.strong,"RESULT",switch_evidence.RESULT):
            yield "flex",src.strong
    rows = []
    with src.pair.runtime() as (play,sim):
        for panel,engine in batches():
            for law,i,film,e,ref in src.challenge(engine,paths):
                forecast = grade.estimate(film,gravity)
                assert forecast==timing[film["seed"]]
                row = measure(panel,law,i,film,e,ref,w,clocks(forecast,offset),play,sim)
                rows.append(row)
            print(panel,len(rows),src.pair.cpu(),flush=True)
    assert len(rows)==120
    panels = {p:[r for r in rows if r["panel"]==p] for p in ("weak","regular","flex")}
    panels["soft"] = [r for r in rows if r["law"]=="soft"]
    panels["all"] = rows
    report = {p:{k:summarize(items,k) for k in KEYS} for p,items in panels.items()}
    pins = {str(f.resolve().relative_to(Path.cwd())):grade.digest(f) for f in paths}
    return dict(rows=rows,report=report,pins=pins)


if __name__=="__main__":
    result = run()
    RESULT.write_bytes(gzip.compress(json.dumps(result,default=serial,sort_keys=True,allow_nan=False).encode(),mtime=0))
    for p,v in result["report"].items():
        print(p,{k:[s["n"],s["floor"],s["first_write"],s["before_first"],s["before_second"]] for k,s in v.items()})
