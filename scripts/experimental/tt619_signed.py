"""Verify changed mean-readout grades from actual signs on the independent native court."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import mujoco

from . import tt619_late_memory as L, tt620_late_transfer as transfer, tt462_streak_witness as W
from .tt37_opponent_audit import guarded, verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes


def verify(course):
    A,S = L.A,L.S
    cases = course.check()["cases"]
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    proofs = []
    start = process_time()
    with S.C.speed.fast_court(),W.court(ready) as (a,cad),patch.object(S.M.C.core,"draw",A.DRAW):
        for i,c in enumerate(cases):
            f = course.ROOT/f"trial-{i:02}.json.gz"
            row = _read(f)
            original = c["legal"] if course is transfer else c["paid"]
            v = row["grade"] if course is transfer else row["roles"]["mean"]
            if v["legal"]==original:
                continue
            src = A.grade_record(c["origin"],c["point"])
            t = row["cut"]["t"]
            tape = src["actions"][:t]+v["commands"]
            assert digest_json(tape[:t])==row["cut"]["prefix"]
            with S.C.NEAR.local.partner.enabled([]):
                a.launch(src["shot"],card=src["card"])
                a.partner.reset(seed=src["card"]["seed"])
                guarded(a,cad)
                for tick,u in enumerate(tape):
                    _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
                    assert not cap and (not done or tick+1==len(tape))
                verify_clearance(a)
                assert digest_json(a.events)==v["events"]
                d = a.point_placements()["delivered"][c["leg"]]
                assert A.receipts.arrival(a.events,d)==c["arrival"]
                y = rally_outcomes(a.events)
                assert len(y)==c["leg"]+1 and y[-1]["reward"]==v["legal"]
                end = mujoco.MjData(cad.model)
                end.qpos[:] = a.data.qpos
                nearest = min(cad.distances(end,horizon=.025),default=None,key=lambda item:item[2])
                clear = a.clearance_result()
                assert clear["samples"]>0 and not clear["penetration_samples"]
                assert not nearest or nearest[2]>=-cad.tolerance
                proofs.append(dict(i=i,id=c["id"],leg=c["leg"],paid=v["legal"],controls=len(tape),
                                   source=_hash(f),actions=digest_json(tape),clearance=clear,
                                   final_m=nearest[2] if nearest else None))
                print(i,c["id"],v["legal"],len(tape),flush=True)
    _write(course.ROOT/"signed.json",dict(protocol=_hash(course.PLAN),verifier=_hash(Path(__file__)),
                                         proofs=proofs,cpu=process_time()-start))


if __name__=="__main__":
    import sys
    verify({"619":L,"620":transfer}[sys.argv[1]])
