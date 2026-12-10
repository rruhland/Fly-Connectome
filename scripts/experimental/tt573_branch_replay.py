"""Reissue a newly earned joint movement and its matched stock controls without running either learner."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import mujoco

from . import tt462_streak_witness as witness, tt571_actuated_course as course
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import guarded, verify_clearance
from .tt4_transfer_trial import _read, _write, _hash

ROOT=Path("artifacts/tt573_new_motor_effects")


def run(stage, index, option):
    plan=_read(ROOT/"protocol.json")
    case=plan[stage][index]
    original=_read(Path(case["origin"]))["points"][case["point"]]
    s=course.S
    ready=_read(s.C.NEAR.source.PLAN)["ready"]
    records=[]
    with (s.C.speed.fast_court(),witness.court(ready) as (arena,cad),s.C.NEAR.local.partner.enabled([]),
          patch.object(s.M.C.core,"draw",course.DRAW)):
        for choice in (0,option):
            path=ROOT/f"{stage}-{index:02d}-{choice:02d}.json.gz"
            row=_read(path)
            t=row["cut"]["t"]
            prefix=original["actions"][:t]
            if digest_json(prefix)!=row["cut"]["prefix"]:
                raise ValueError("Different original signed approach")
            arena.launch(original["shot"],card=original["card"])
            arena.partner.reset(seed=original["card"]["seed"])
            guarded(arena,cad)
            commands=prefix+row["actual_suffix"]
            for step,u in enumerate(commands,1):
                _,_,done,cap,_=arena.exchange(u,s.MP.FAR_COMMAND)
                if (done or cap) and step<len(commands):
                    raise ValueError("Replay terminated early")
            verify_clearance(arena)
            places=arena.point_placements()
            if digest_json(arena.events)!=digest_json(row["events"]) or digest_json(places)!=digest_json(row["placements"]):
                raise ValueError("Recorded events or placements differ at native reissue")
            target=course.receipts.pair_result(dict(events=arena.events,placements=places),case["leg"])
            if target!=row["target"] or target["incoming"]!=case["arrival"]:
                raise ValueError("Different earned target or entering physical ball")
            end=mujoco.MjData(cad.model)
            end.qpos[:]=arena.data.qpos
            nearest=min(cad.distances(end,horizon=.025),default=None,key=lambda v:v[2])
            if nearest and nearest[2]<-cad.tolerance:
                raise ValueError("Final pose fails clearance")
            records.append(dict(option=row["intent_name"],source_sha256=_hash(path),controls=len(commands),
                common_prefix_sha256=row["cut"]["prefix"],matched_arrival=case["arrival"],target=target,
                exact_native_events_and_placements=True,clearance=arena.clearance_result(),
                terminal_clearance_m=None if nearest is None else nearest[2]))
    _write(ROOT/f"independent-{stage}-{index:02d}-{option:02d}.json",dict(id=case["id"], stage=stage,entries=records,
        source=_hash(ROOT/"protocol.json"),selection="Mechanism witness selected after observing the practice result."))
    print(case["id"],[(r["option"],r["target"],r["clearance"]["samples"]) for r in records])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("practice","held"))
    p.add_argument("index",type=int)
    p.add_argument("option",type=int)
    args=p.parse_args()
    run(args.stage,args.index,args.option)
