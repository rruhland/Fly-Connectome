"""Confirm same-timestamp wide reuse over a complete already assayed optical point."""

import argparse
from contextlib import contextmanager
from unittest.mock import patch
from time import perf_counter

import numpy as np

from . import tt139_exact_screen as f
from . import tt75_forward_install as forward
from .tt139_exact_retina import SameExposureWide
from .tt29_fast_camera import CachedStereoRenderer
from .tt54_packed_stereo import PackedStereo
from .tt46_continuous_season import Player,CARRY,fresh
from .tt39_carry_joints import Carried
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT, mpc, course,school = f.ROOT,f.mpc,f.school.course,f.school
PLAN,OUT=ROOT/"whole-point.protocol.json",ROOT/"whole-point.json.gz"
SLOT=2


@contextmanager
def exact_wide_for_forward(mpc):
    """Scope to new ordinary forward-only resources and one point per arena.

    Compose around tt75_forward_install.install. Not for a host changing
    physical geometry, role colors or camera placement at the same time.
    """
    standard=mpc.resources
    def create(arena):
        optic,*rest=standard(arena)
        # New stock fixed-view resources in their own unchanged point arena.
        if type(optic) in (CachedStereoRenderer,PackedStereo):
            optic=SameExposureWide(optic,lambda:float(arena.data.time))
        return (optic,*rest)
    with patch.object(mpc,"resources",create):
        yield


def seal():
    if not _read(ROOT/"prefix-parity.json")["complete"]:raise ValueError("Need multiple raw-equivalent prefixes")
    original=_read(f.SOURCE)
    r=original["rows"][SLOT]; c=original["cards"][SLOT]
    data=dict(archive=_hash(f.SOURCE),source_protocol=_hash(f.SETTINGS),prefix_proof=_hash(ROOT/"prefix-parity.json"),
                card=c,id=c["id"],slot=SLOT,actions=len(r["actions"]),
                rule="Replay the complete recorded 9060 point as a current native closed-loop forward-only actor, with the same saved starting memory, shot and normal opponent. New computation only coalesces identical physical-clock wide camera requests in a fresh unchanged arena. Compare the full actuator tape, referee, RGB-derived estimates and every 120 Hz public sample to the immutable reference. No re-run of the 32-game docket and no new performance claim from older CPU timings.")
    if PLAN.exists() and _read(PLAN)!=data:raise ValueError("Complete-point assignment changed")
    _write(PLAN,data)


def run():
    p=_read(PLAN)
    if p["archive"]!=_hash(f.SOURCE) or p["source_protocol"]!=_hash(f.SETTINGS) or p["prefix_proof"]!=_hash(ROOT/"prefix-parity.json"):
        raise ValueError("Frozen complete point changed")
    orig=_read(f.SOURCE); settings=_read(f.SETTINGS)["settings"]
    reference=orig["rows"][p["slot"]]; c=p["card"]; ready=orig["ready"]
    rank=fresh.shot.Coverage(_read(fresh.RISK))
    with np.load(mpc.BANK) as z:
        raw=mpc.DeepField(z,"local")
    with school.enabled(),mpc.centered(ready),exact_wide_for_forward(mpc):
        a=mpc.arena();camera,rig,*limits=mpc.resources(a)
        session=forward.Session(a,rig,camera,settings)
        with patch.object(mpc,"Fragments",lambda b,e: Carried(b,e,practice=[course.PRACTICE],held={x["id"] for x in orig["cards"]})):
            actor=Player(mpc.BANK,raw,coverage=rank,variant="elastic",budget=28)
        try:
            course.resume(actor,CARRY.with_suffix("").with_suffix(".npz"),_read(CARRY))
            beginning=perf_counter()
            with forward.attach(actor,session) as audit:
                row=mpc.play(a,camera,rig,*limits,ready,c,reference["shot"],raw,actor,course.OPTIC,"frozen",240)
            wall=perf_counter()-beginning
            existing=reference["forward_observer"]
            eq={k:digest_json(row[k])==digest_json(reference[k]) for k in ("actions","events","placements","score","searches","memory","motor_audit")}
            eq["all_dense_samples"]=session.points==existing["public_points"]
            eq["all_forward_estimates"]=len(audit["decisions"])==len(existing["decisions"]) and all(
                (new["source"]=="dense")== (old["forward_source"]=="upgraded") and
                (new["source"]!="dense" or new["dense_pv"]==old["belief"])
                for old,new in zip(existing["decisions"],audit["decisions"]))
            r=dict(protocol=_hash(PLAN),id=c["id"],verification=eq,
                   actor_controls=len(row["actions"]),source_controls=p["actions"],
                   whole_cpu_s=row["runtime_cpu_s"],wall_s=wall,
                   sensor_stats=session.stats(),wide_renders=camera.renders,wide_hits=camera.hits,
                   wide_cpu_s=camera.cpu,source_older_cpu_s=reference["runtime_cpu_s"],
                   own_returns=row["score"]["learner"],complete_natural=row["events"][-1]["kind"]=="point")
            _write(OUT,r)
            print(r,flush=True)
            if not all(eq.values()):raise ValueError("Exact forward-only physical point did not reproduce archive")
        finally:
            actor.close();session.close();camera.renderer._gl_context.make_current();camera.close();a.close()


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("mode",choices=("seal","run"))
    globals()[q.parse_args().mode]()
