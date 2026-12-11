"""Independent signed command replay for every changed physical intervention."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco

from . import tt629_joint_projection as T, tt462_streak_witness as W
from .tt37_opponent_audit import guarded, verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _hash, _write


def verify():
    p = T.check()
    summary = T.ROOT/"summary.json"
    stats = _read(summary)["stats"]
    A,S = T.A,T.S
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    proofs = []
    start = process_time()
    with S.C.speed.fast_court(),W.court(ready) as (a,cad),patch.object(S.M.C.core,"draw",A.DRAW):
        for role in T.ROLES:
            for i in stats[role]["saved"]+stats[role]["lost"]:
                c = p["cases"][i]
                f = T.ROOT/f"trial-{i:02}.json.gz"
                v = _read(f)["roles"][role]
                src = A.grade_record(c["origin"],c["point"])
                t = v["cut"]["t"]
                tape = src["actions"][:t]+v["actual_suffix"]
                assert digest_json(tape[:t])==v["cut"]["prefix"]
                with S.C.NEAR.local.partner.enabled([]):
                    a.launch(src["shot"],card=src["card"])
                    a.partner.reset(seed=src["card"]["seed"])
                    guarded(a,cad)
                    for tick,u in enumerate(tape):
                        _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
                        assert not cap and (not done or tick+1==len(tape))
                    verify_clearance(a)
                    assert digest_json(a.events)==digest_json(v["events"])
                    assert digest_json(a.point_placements())==digest_json(v["placements"])
                    end = mujoco.MjData(cad.model)
                    end.qpos[:] = a.data.qpos
                    nearest = min(cad.distances(end,horizon=.025),default=None,key=lambda item:item[2])
                    clear = a.clearance_result()
                    assert clear["samples"] and not clear["penetration_samples"]
                    assert not nearest or nearest[2]>=-cad.tolerance
                    proofs.append(dict(i=i,role=role,controls=len(tape),target=v["target"],source=_hash(f),
                                       actions=digest_json(tape),clearance=clear,final_m=nearest[2] if nearest else None))
                    print(i,role,len(tape),flush=True)
    _write(T.ROOT/"signed.json",dict(summary=_hash(summary),verifier=_hash(Path(__file__)),
                                     proofs=proofs,cpu=process_time()-start))


if __name__=="__main__":
    verify()
