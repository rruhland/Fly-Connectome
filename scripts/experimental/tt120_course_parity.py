"""Two preassigned, complete ordinary live points with/without native continuation."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt54_exact_speed as timing
from . import tt120_native_continuation as opt
from . import tt120_overlap_profile as profile
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

mpc, course, season = timing.mpc, timing.course, timing.season
school = profile.school
ROOT = profile.ROOT
PLAN, OUT = ROOT/"game-protocol.json", ROOT/"game-parity.json.gz"
SEASON = Path("artifacts/tt46_season/learning.json.gz")
CASES = ((timing.STOCK,15541), (SEASON,2707))
CHECK = ("actions", "events", "placements", "score", "searches", "memory", "motor_audit")


def seal():
    fixed = (timing.STOCK, SEASON, opt.CPP, mpc.BANK, course.OPTIC, course.PRACTICE, season.CARRY,
             season.CARRY.with_suffix("").with_suffix(".npz"), season.fresh.RISK)
    cases = []
    for i,(p,k) in enumerate(CASES):
        d = _read(p)
        j,c = next((j,c) for j,c in enumerate(d["cards"]) if c["id"]==k)
        cases.append(dict(c=c,shot=d["rows"][j]["shot"],ready=d["ready"],
                          order=["ordinary","resume"] if i==0 else ["resume","ordinary"]))
    p = dict(sources={str(f):_hash(f) for f in fixed}, cases=cases,
             rule="Ordinary TT54 combined speed benchmark and one separate short release. Alternate native execution order. Each arm restores the identical ordinary centered motor bank. Run one real point in live mode, learn from actual referee returns, compare complete RGB, actions, notes, events and final motor bank. No change to detector, observation, forecast targets, control, physics, or reward.")
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError("Changed fixed timing pair")
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,p)


class Clock:
    def __init__(self):
        self.s = 0.0
        self.calls = 0

    def wrap(self, f):
        def timed(*args,**kwargs):
            start=process_time()
            try:
                return f(*args,**kwargs)
            finally:
                self.s += process_time()-start
                self.calls += 1
        return timed


def run():
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f,h in p["sources"].items()):
        raise ValueError("Changed fixed source")
    d = _read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d["protocol"] != _hash(PLAN):
        raise ValueError("Unexpected timing tape")
    carry = _read(season.CARRY)
    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with np.load(mpc.BANK) as f:
        raw=mpc.DeepField(f,"local")
    begun, wall = process_time(), perf_counter()
    opt.kernel()  # One-time library build is not part of point runtime.
    d.setdefault("one_time_library_load",dict(cpu_s=process_time()-begun,wall_s=perf_counter()-wall))
    with school.enabled():
        for i,item in enumerate(p["cases"]):
            if i >= len(d["rows"]):
                d["rows"].append(dict(id=item["c"]["id"], arms={}, parity=None))
            current = d["rows"][i]
            c,ready=item["c"],item["ready"]
            with mpc.centered(ready):
                a=mpc.arena()
                cam,rig,stride,lo,hi=mpc.resources(a)
                try:
                    for mode in item["order"]:
                        if mode in current["arms"]:
                            continue
                        with patch.object(mpc,"Fragments",lambda b,e:timing.Carried(b,e,practice=[course.PRACTICE],held={z[1] for z in CASES})):
                            actor=opt.ContinuePlayer(mpc.BANK,raw,coverage=rank,variant="elastic",budget=28,
                                                     continuation=(mode=="resume"))
                        try:
                            course.resume(actor,season.CARRY.with_suffix("").with_suffix(".npz"),carry)
                            manager=actor.continuation
                            if mode=="resume" and manager is None:
                                raise ValueError("TT120 native optimization unavailable")
                            clock=Clock()
                            if manager is not None:
                                manager.original = clock.wrap(manager.original)
                            with patch.object(actor.engine.predict,"trajectories",clock.wrap(actor.engine.predict.trajectories)):
                                output=timing.play(mode,a,c,cam,(rig,stride,lo,hi),actor,raw,
                                    dict(ready=ready,shot=item["shot"]),profiled=False,cap=240)
                            target=ROOT/f"{c['id']}-{mode}.npz"
                            began_save=process_time()
                            output["retained_sha256"]=course.save(actor,target)
                            output["checkpoint_cpu_s"]=process_time()-began_save
                            output["resume_hits"]=manager.hits if manager else 0
                            output["data_slots"]=manager.allocated(manager.pool) if manager else 0
                            output["pool_bytes"]=manager.memory(manager.pool) if manager else 0
                            output["native_call_clock_cpu_s"]=clock.s
                            output["native_calls"]=clock.calls
                            current["arms"][mode]=output
                            _write(OUT,d)
                            print(c["id"], mode, output["row"]["score"]["learner"], len(output["row"]["actions"]),
                                  "cpu", round(output["cpu_without_pixel_audit_s"],4),"native",round(clock.s,4),
                                  "hits",output["resume_hits"],flush=True)
                        finally:
                            actor.close()
                finally:
                    cam.renderer._gl_context.make_current()
                    cam.close()
                    a.close()
            one,two=[current["arms"][k] for k in ("ordinary","resume")]
            keys = {k:digest_json(one["row"][k]) == digest_json(two["row"][k]) for k in CHECK}
            keys.update({k:one[k]==two[k] for k in ("rgb_sha256","retained_sha256")})
            keys["natural"] = all(v["row"]["events"][-1]["kind"]=="point" for v in (one,two))
            if not all(keys.values()):
                raise ValueError(f"Ordinary paired point lost parity: {keys}")
            current["parity"]=keys
            _write(OUT,d)
    totals=Counter()
    for c in d["rows"]:
        for mode,arm in c["arms"].items():
            for k in ("cpu_without_pixel_audit_s","wall_s","native_call_clock_cpu_s","resume_hits"):
                totals[f"{mode}_{k}"]+=arm[k]
    d.update(totals=dict(totals),complete=True)
    _write(OUT,d)
    print(dict(totals),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","run"))
    seal() if p.parse_args().mode=="seal" else run()
