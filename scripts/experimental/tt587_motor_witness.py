"""Reissue the first acquired and independently transferred new motor recovery with CAD."""
import os
from unittest.mock import patch

import mujoco

from . import tt462_streak_witness as witness
from . import tt587_motor_discovery as course
from .tt37_opponent_audit import guarded, verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash


def verify(arena, cad, case, data):
    a = course.history.A
    source = a.grade_record(case["origin"],case["point"])
    prefix = source["actions"][:data["cut"]["t"]]
    if digest_json(prefix)!=data["cut"]["prefix"]:
        raise ValueError("Original signed history mismatch")
    actions = prefix + data["actual_suffix"]
    arena.launch(source["shot"],card=source["card"])
    arena.partner.reset(seed=source["card"]["seed"])
    guarded(arena,cad)
    for i,u in enumerate(actions):
        _,_,done,truncated,_ = arena.exchange(u,a.S.MP.FAR_COMMAND)
        if (done or truncated) and i+1 != len(actions):
            raise ValueError("Replay terminated early")
    verify_clearance(arena)
    places = arena.point_placements()
    for actual,stored in ((arena.events,data["events"]), (places,data["placements"])):
        if digest_json(actual)!=digest_json(stored):
            raise ValueError("Signed physical events or placements changed")
    result = a.receipts.pair_result(dict(events=arena.events, placements=places),case["leg"])
    if result!=data["target"]:
        raise ValueError("Legal count or measured reply differs")
    final = mujoco.MjData(cad.model)
    final.qpos[:] = arena.data.qpos
    closest = min(cad.distances(final,horizon=.025),default=None,key=lambda q:q[2])
    clear = arena.clearance_result()
    if clear["penetration_samples"] or closest and closest[2]<-cad.tolerance:
        raise ValueError("Physical penetration")
    return dict(signed=digest_json(actions),events=digest_json(arena.events),placements=digest_json(places),
                score=result,clocks=len(actions),CAD=clear,endpoint_clearance=None if closest is None else closest[2])


def main():
    os.sched_setaffinity(0,{1})
    plan = course.seal()
    outcome = _read(course.ROOT/"results.json")
    proofs = []
    a = course.history.A
    ready = _read(a.S.C.NEAR.source.PLAN)["ready"]
    with (a.S.C.speed.fast_court(),witness.court(ready) as (arena,cad),a.S.C.NEAR.local.partner.enabled([]),
          patch.object(a.S.M.C.core,"draw",a.DRAW)):
        selected_cases = [(stage, arm, i) for stage, arm in (("practice","search"),("held","warm"),("held","cold"))
                          for i,r in enumerate(outcome[stage]) if r["arms"][arm]["first"] is not None]
        for stage, arm, index in selected_cases:
            case = plan["develop" if stage=="practice" else "held"][index]
            rec = outcome[stage][index]["arms"][arm]
            path = course.file(stage,index,arm,rec["first"]-1)
            selected = _read(path)
            default = course.history.dest(case,0)
            base = _read(default)
            repairs = verify(arena,cad,case,selected["trial"])
            before = verify(arena,cad,case,base)
            if before["score"]["legal"] or not repairs["score"]["legal"] or before["score"]["incoming"]!=repairs["score"]["incoming"]:
                raise ValueError("Recovery is not on an identical earlier failed ball")
            donor = None
            if selected["source"] is not None:
                src = next(i for i,c in enumerate(plan["develop"]) if c["id"]==selected["source"])
                dpath = course.file("practice",src,"search",selected["source_sample"])
                learned = _read(dpath)
                if learned["law"]!=selected["law"] or learned["id"]==case["id"]:
                    raise ValueError("Transferred five-joint law differs from recorded experience")
                donor = dict(id=learned["id"],legal=learned["legal"],sha256=_hash(dpath),
                             signed_proof=verify(arena,cad,plan["develop"][src],learned["trial"]))
            proofs.append(dict(stage=stage,arm=arm,id=case["id"],attempt=rec["first"],independent_case=case["parent_id"],
                               original_sha256=_hash(default),selected_sha256=_hash(path),donor=donor,reference=before,learned=repairs))
    _write(course.ROOT/"signed-recoveries.json",dict(proofs=proofs,plan=_hash(course.PLAN),near_actor=False,camera=False))
    print([(p["arm"],p["id"],p["attempt"]) for p in proofs])


if __name__=="__main__":
    main()
