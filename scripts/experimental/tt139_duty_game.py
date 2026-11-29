"""Bounded new matched physical points for the approximate public duty gate."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt139_held_duty as duty
from . import tt139_live_wide as wide0
from .tt139_exact_screen import Wide
from .tt139_exact_retina import SameExposureWide
from . import tt75_forward_install as forward
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT, mpc, school, course=wide0.ROOT,wide0.mpc,wide0.school,wide0.course
SOURCE=Path("artifacts/tt46_season/learning.json.gz")
PLAN,OUT=ROOT/"duty-games.protocol.json",ROOT/"duty-games.json.gz"
TARGET=(11809,10053)
MODES=("reference","coalesced-event-driven")


def seal():
    held=_read(duty.OUT)
    if not held["complete"] or not held["screen_pass"]:raise ValueError("Held physical camera gate vetoed deployment test")
    source=_read(SOURCE); rng=np.random.default_rng(13920261129)
    spec=[]
    for k in TARGET:
        i,c=next((i,c) for i,c in enumerate(source["cards"]) if c["id"]==k)
        spec.append(dict(card=dict(c,reply_seed=int(rng.integers(1,2**30))),shot=source["rows"][i]["shot"]))
    paths=(SOURCE,duty.OUT,duty.PLAN,wide0.CARRY,wide0.CARRY.with_suffix("").with_suffix(".npz"))
    r=dict(files={str(p):_hash(p) for p in paths},points=spec,ready=source["ready"],cap=240,
          rule="Two previously uninstrumented broad releases outside the TT75 source-eight and held crop set, with new independent future replies. One ordinary native launch per condition per physical assignment. Both use the same TT46 frozen motor bank and forward-only adapter; only the candidate has exact coalescing and the preassigned public outbound pause. All actual actions, retina and learned-state measurements are saved regardless of physical outcome, and both points must be exact to recommend the event-driven mode as behavior preserving. Historical releases chosen for bounded known runtime, not performance under the new sensor.")
    if PLAN.exists() and _read(PLAN)!=r:raise ValueError("Changed physical matched assignment")
    _write(PLAN,r)


def compare(one,two):
    a,b=one["tape"],two["tape"]
    eq={k:digest_json(a[k])==digest_json(b[k]) for k in ("actions","events","placements","score","searches","memory","motor_audit")}
    t=next((j for j,(u,v) in enumerate(zip(a["actions"],b["actions"])) if u!=v),None)
    n_dense=0
    for j,(x,y) in enumerate(zip(one["forward"],two["forward"])):
        if t is not None and j>t:break
        n_dense+=x["source"]!=y["source"] or x["dense_pv"]!=y["dense_pv"] or x["dense_spin"]!=y["dense_spin"]
    return dict(tapes_equal=eq,first_control_change=t,unequal_dense_decisions_before_control_change=n_dense)


def run():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p["files"].items()):raise ValueError("Changed game inputs")
    d=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d["protocol"]!=_hash(PLAN):raise ValueError("Wrong matched game docket")
    settings=_read(duty.PLAN)["settings"]; ready=p["ready"]; carry=_read(wide0.CARRY)
    rank=wide0.fresh.shot.Coverage(_read(wide0.fresh.RISK))
    with np.load(mpc.BANK) as f:
        raw=mpc.DeepField(f,"local")
    with school.enabled(),mpc.centered(ready):
        for i,point in enumerate(p["points"]):
            c=point["card"]
            if i>=len(d["rows"]):d["rows"].append(dict(id=c["id"],arms={}))
            now=d["rows"][i]
            for mode in MODES if not i%2 else reversed(MODES):
                if mode in now["arms"]:continue
                optim=mode!=MODES[0]
                a=mpc.arena(); wide,rig,*lim=mpc.resources(a)
                shared=SameExposureWide(wide,lambda:float(a.data.time)) if optim else wide
                ordinary=Wide(shared)
                session=(duty.Attention if optim else forward.Session)(a,rig,shared,settings)
                with patch.object(mpc,"Fragments",lambda b,e:wide0.Carried(b,e,practice=[course.PRACTICE],held={r["card"]["id"] for r in p["points"]})):
                    actor=wide0.Player(mpc.BANK,raw,variant="elastic",budget=28,coverage=rank)
                try:
                    course.resume(actor,wide0.CARRY.with_suffix("").with_suffix(".npz"),carry)
                    step=actor.step
                    def phase(tick,eye,x,q,ref,base):
                        if optim:session.public(x)
                        return step(tick,eye,x,q,ref,base)
                    t=perf_counter()
                    with forward.attach(actor,session) as audit,patch.object(actor,"step",phase):
                        row=mpc.play(a,ordinary,rig,*lim,ready,c,point["shot"],raw,actor,course.OPTIC,"frozen",p["cap"])
                    wall=perf_counter()-t
                    stats=session.stats()
                    cameras=stats["camera_cpu_seconds"]+ordinary.cpu
                    now["arms"][mode]=dict(tape=row,sensor=stats,complete_natural=row["events"][-1]["kind"]=="point",
                        omitted=getattr(session,"omitted",0),ordinary_wide_cpu_s=ordinary.cpu,
                        render_cpu_s=cameras,actor_wide=ordinary.renders,wide_coalesced=getattr(shared,"hits",0),
                        forward=audit["decisions"],public_points=session.points,wall_s=wall)
                    _write(OUT,d)
                    print(c["id"],mode,row["score"]["learner"],len(row["actions"]),
                          "sensor",round(cameras,2),"whole",round(row["runtime_cpu_s"],2),
                          "samples",stats["camera_calls"],"omitted",getattr(session,"omitted",0),flush=True)
                finally:
                    actor.close();session.close();wide.renderer._gl_context.make_current();wide.close();a.close()
            now["comparison"]=compare(*(now["arms"][m] for m in MODES))
            _write(OUT,d)
    d["complete"]=True
    _write(OUT,d)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("mode",choices=("seal","run"))
    globals()[q.parse_args().mode]()
