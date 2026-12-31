"""CL1999. Native scores and independent signed distances at every physics step."""
from pathlib import Path
from contextlib import contextmanager
from time import process_time
from unittest.mock import patch
import json
import sys

import numpy as np
from . import court_speed_loops as fast

ROOT=Path("artifacts/cl1999_rival_clearance")
PLAN=ROOT/"PROTOCOL.md"
PANELS={"earlier":"cl1987_rival_settle","settle":"cl1993_rival_confirm",
        "high":"cl1993_rival_confirm","baseline":"cl1986_rival_random"}
ROLES={"earlier":"settle","baseline":"high"}


def describe(files):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt37_opponent_audit as audit, tt29_arm_clearance as check
    from . import intercept_games as study
    stock=study.game.game.cap.opening
    stand=stock.live.base.stand
    files.update([Path(__file__),Path(fast.__file__).with_suffix(".cpp"),PLAN])
    files.update(Path(m.__file__) for m in
                 (w,w.W,w.N,w.G.S.C.speed,far,study,study.game.game,stand,stock,check,audit,fast,fast.court_speed))
    return w,far,stand,stock


@contextmanager
def court(ready,files):
    w,far,stand,stock=describe(files)
    with (fast.enabled() as counts,stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a,cad),patch.object(w.N,"S",far),w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model,"stock")
        stock.geometry(cad.model,"stock")
        assert a.model.nq==cad.model.nq
        assert [a.model.joint(i).name for i in range(a.model.njnt)]==[
                cad.model.joint(i).name for i in range(cad.model.njnt)]
        a.max_steps=1000000
        yield w,a,cad,counts


class Inspector:
    """Called only with shadow coordinates. The caller never writes to a live arena."""
    tolerance=0.

    def __init__(self,cad):
        self.cad=cad
        self.model=cad.model
        self.n=0
        self.minimum={}
        self.episodes=[]

    def record(self,body,surface,distance):
        d=float(distance)
        key=body+" vs "+surface
        if key not in self.minimum or d<self.minimum[key][0]:
            self.minimum[key]=(d,self.n)
        if d<0.:
            if self.episodes and self.episodes[-1]["end"]==self.n-1 and self.episodes[-1]["pair"]==key:
                x=self.episodes[-1]
                x["end"]=self.n
                x["minimum"]=min(x["minimum"],d)
            else:
                self.episodes.append(dict(pair=key,start=self.n,end=self.n,minimum=d))

    def distances(self,shadow,*,horizon):
        found=list(self.cad.distances(shadow,horizon=horizon))
        for body,other,distance in found:
            self.record(body,other,distance)
        self.n+=1
        return found

    def report(self,arena,proof):
        from scripts.experimental import tt37_opponent_audit as audit
        audit.verify_clearance(arena)
        d=arena._cad_reader[1]
        assert self.n==round(arena.data.time*480) and abs(arena.model.opt.timestep-1/480.)<1.e-12
        d.qpos[:]=arena.data.qpos
        self.distances(d,horizon=.025)
        elapsed=self.n
        stamps=proof["stats"]["near_score_times"]
        for x in self.episodes:
            x["credits_before"]=int(sum(t<x["start"]/480.-1.e-9 for t in stamps))
        return dict(n=elapsed,scored=proof["count"]["closing"],replies=proof["stats"]["answered"],
                    nearest=self.minimum,overlap=self.episodes)


def replay(w,a,cad,g):
    score=0
    results=[]
    for p in g["points"]:
        monitor=Inspector(cad)
        native=a.launch
        def begin(*args,**kwargs):
            changed=native(*args,**kwargs)
            w.W.guarded(a,monitor)
            return changed
        try:
            with patch.object(a,"launch",begin):
                proof=w.replay(a,p,score)
            results.append(monitor.report(a,proof))
            score=proof["count"]["closing"]
        finally:
            a.sample_clearance(False)
    assert score==g["returns"] and proof["count"]["own_received_fault"]
    return results


def run(panel,pilot=False):
    sys.setrecursionlimit(7600)
    start=process_time()
    from . import rival_games_native as game
    root=ROOT.parent/PANELS[panel]
    role=ROLES.get(panel,panel)
    stats=root/f"{role}.json"
    expected=json.loads(stats.read_bytes())
    files={stats,Path(game.__file__)}
    rows=[]
    indices=[23] if pilot else range(24)
    ready=game.read(root/f"{role}-0.json.gz")["ready"]
    files.add(root/f"{role}-0.json.gz")
    with court(ready,files) as (w,a,cad,counts):
        for i in indices:
            path=root/f"{role}-{i}.json.gz"
            data=game.read(path)
            assert data["i"]==i and data["ready"]==ready
            files.add(path)
            row=replay(w,a,cad,data["game"])
            assert row[-1]["scored"]==expected["rows"][i]["score"]
            rows.append(dict(i=i,points=row))
            print(panel,i,row[-1]["scored"],[x["overlap"][:3] for x in row],
                  round(process_time()-start,2),flush=True)
    if not pilot:
        with (ROOT/f"{panel}.json").open("x") as f:
            json.dump(dict(rows=rows,pins=game.pins(files),counts=dict(counts),
                           cpu=process_time()-start),f,indent=2,allow_nan=False)
            f.write("\n")


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2:]==["pilot"])
