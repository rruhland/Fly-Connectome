"""CL1896. Offline replay. Sample the trajectory independently of collision time."""
from contextlib import contextmanager
import csv
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import low_deceleration as actor, setup_generalization_score as prior
from .setup_generalization_score import panel, source, pair, bench, old, data, mechanical

ROOT = Path("artifacts/cl1896_low_deceleration")
RESULT = ROOT/"results.json.gz"
SHORT = source.ROOT/"results.json.gz"
PLAN = ROOT/"PROTOCOL.md"
LOCK = "de17d52558dd3f01323283aa55c1e7389e2e6f384d8c8d67f6c78a2d38095a8e"


@contextmanager
def positions():
    """Log blade center at every physical substep. The ordinary sim grades all contacts."""
    src = pair.probe()
    token = "V next=base+n*flex;"
    assert src.count(token)==1
    src = src.replace(token,token+"""
        double* record=hits+7*(22*j+k-1);
        record[0]=(s.at+j+f)/30;
        record[1]=next[1]*1000.;
        record[2]=next[2]*1000.;
        face=next; n0=n;
        continue;
    """)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"positions.so"
        subprocess.run(["c++","-O3","-std=c++17","-ffp-contract=off","-shared","-fPIC",
                        "-x","c++","-","-o",str(path)],input=src,text=True,check=True)
        fun = ct.CDLL(str(path)).impact
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        fun.argtypes = [array,array,ct.c_int,ct.c_int,ct.c_int,array]
        fun.restype = None
        def record(p,tapes):
            u = np.ascontiguousarray(tapes,dtype=float)
            params = np.r_[p,0.,0.]
            n,t,j = u.shape
            assert params.shape==(144,) and j==5
            out = np.zeros((n,t*22,7))
            fun(params,u,n,t,22*t,out)
            assert np.all(np.diff(out[0,:,0])>0.) and (out[:,:,0]==out[0,:,0]).all()
            return out[0,:,0],out[:,:,1:3]
        yield record


def dispatch(s,q,row):
    marks = [(f.read,f.stamp,f.gap,s.x[f.slot]) for f in data.obs.observations(s.frames)]
    events = actor.decide(marks,q,row["forecast"])
    if row.get("revision"):
        np.testing.assert_allclose([events["rise"]["read"],events["rise"]["speed"]],
                                   [row["confirmed"],row["revision"]["early"]],rtol=0,atol=1.e-8)
    return events


def historic(earlier):
    raw = subprocess.check_output(["git","show",prior.ENC])
    assert sha256(raw).hexdigest()==earlier["pins"][prior.ENC]
    readings = list(csv.DictReader(raw.decode().splitlines()))
    result = []
    for (i,s), d in zip(data.desk({}),earlier["groups"]["desk40"],strict=True):
        enc = [(float(v["read_ms"]),[float(v[f"enc_{j}_deg"]) for j in ("shoulder","elbow","wrist")])
               for v in readings if int(v["id"])==i]
        result.append(dict(d,events=dispatch(s,enc,d)))
    return result


def assess(e,r,observed,w,play,sim,center):
    p, = e["p"]
    start = e["r"]["start"]
    events = {}
    origin = source.timing.onset(r)
    if start is not None:
        assert abs(origin-(start+1)/30)<1.e-8
        enc = [(1000*(t["obs"]["now"]-origin),t["encoder"]) for t in r["trace"][16:]]
        events = dispatch(data.simulation(r["detections"]),enc,observed)
    x,cuts = actor.commands(e["x"],events,w)
    u,q,slots = mechanical.evaluate(e,r,x,play,sim)
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0],[t["measured"][1:4] for t in r["trace"][16:]],atol=1.e-8,rtol=0)
    hits = sim(p,u,e["setup"])
    h = hits[0]
    np.testing.assert_allclose(h[h[:,3]>0,:5],np.array(e["r"]["expected"]).reshape(-1,5),
                               atol=1.e-7,rtol=0)
    assert slots[0]["n"]==old.check.count(r,45) and slots[0]["high"]==old.check.count(r,50)
    clock,pos = center(p,u)
    first_low = (observed.get("exposure") or [None])[0]
    for j,(role,d) in enumerate(zip(actor.ROLES,slots,strict=True)):
        cut = cuts[role]
        cut = None if cut is None else start+cut+1
        if cut is None:
            assert d["first"] is None
        else:
            assert d["first"] is None or d["first"]>=cut
        at = min(h[1,3],hits[j,1,3])
        if start is None or at <= 0.:
            d["change"] = None
            continue
        end = np.argmin(abs(clock-at))
        assert abs(clock[end]-at)<1.e-9
        delta = pos[j,:end+1]-pos[0,:end+1]
        shifted = prior.first((np.abs(q[j]-q[0])>=actor.skill.STEP*.5).any(axis=1))
        issue = d["first"]
        first = np.flatnonzero(abs(delta[:,0])>=1.)
        if issue is not None:
            assert np.max(np.abs(delta[clock[:end+1]<=issue/30+1.e-9]),initial=0.)<=1.e-8
        low = None if first_low is None else first_low["mid"]+origin*1000
        d["change"] = dict(delta=delta[-1],radius=1000*(hits[j,1,2]-h[1,2]),
            speed=1000*(hits[j,1,0]-h[1,0]),rise=1000*(hits[j,1,1]-h[1,1]),
            issue=issue is not None and issue/30<at,moved=shifted is not None and shifted/30<at,
            lead=None if cut is None else 1000*(at-cut/30),
            first_mm=None if not len(first) or low is None else clock[first[0]]*1000-low,
            from_low=None if low is None else [None if v is None else v*1000/30-low
                                               for v in (cut,issue,shifted)])
    return dict(seed=r["seed"],events=events,start=start,**dict(zip(actor.ROLES,slots,strict=True)))


def main():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    earlier = pair.read(prior.RESULT)
    natural = pair.read(SHORT)["rows"]
    groups = earlier["groups"]
    files = [Path(__file__),SHORT,PLAN,prior.RESULT,prior.SCALE,prior.table_observer.TRAIN,
             *source.inputs(),pair.run.CPP,*(Path(m.__file__) for m in (actor,actor.observer,
             actor.skill,actor.reach,source,prior,data,data.obs,prior.table_observer,panel,old,
             old.films,mechanical,bench,bench.governor.screen,pair,pair.common,pair.fit,
             pair.fit.law,pair.fit.timing,pair.fit.motor,mechanical.prior.verifier,
             mechanical.prior.verifier.quality,mechanical.prior.verifier.quality.motion_quality))]
    scale = np.array(json.loads(prior.SCALE.read_bytes())["models"][-1]["scale"])
    constants = prior.table_observer.learned()
    physics = old.archive.sim.constants()
    fit = bench.governor.screen.weights()
    law = source.law("online")
    weights = np.asarray(law["depth"])
    rows = []
    with positions() as center, pair.runtime() as (play,sim):
        for name in ("natural","visible","hidden"):
            for i,d in enumerate(groups[name],24 if name=="hidden" else 0):
                fresh = name!="natural"
                path = panel.path(i) if fresh else source.path(i,"online")
                assert sha256(path.read_bytes()).hexdigest()==earlier["pins"][str(path)]
                files.append(path)
                film, = pair.read(path)
                assert film["seed"]==d["seed"]
                _,state = prior.ready(film,constants,scale)
                with (panel.config(i) if fresh else source.config(i,"online")):
                    j = panel.index(i) if fresh else i
                    p = old.mechanics(j,film,physics) if fresh else np.array(natural[i]["params"])
                    e = bench.prepare(j,film,p,state,law,fit)
                row = assess(e,film,d,weights,play,sim,center)
                rows.append(dict(row,panel="original" if fresh else name,i=i,name=name))
                if len(rows)%6==0:
                    print(name,len(rows),round(pair.cpu(),3),flush=True)
    desk = historic(earlier)
    pins = {k:v for k,v in earlier["pins"].items() if ":" in k}
    source.sessions.base.write(RESULT,dict(rows=rows,desk=desk,cpu=pair.cpu(),
                                          pins=source.films.src.pins(files)|pins))


if __name__=="__main__":
    main()
