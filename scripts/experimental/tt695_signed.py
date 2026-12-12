"""Reissue changed TT695 outcomes with native opponent draws and geometry checks."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import mujoco

from . import tt695_outbound_stance as T, tt462_streak_witness as W
from .tt37_opponent_audit import guarded,verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

A,S = T.A,T.A.S


def run():
    p = T.check()
    cases = {c["index"]:c for c in p["held"]}
    audit = _read(T.ROOT/"audit.json")
    assert audit["protocol"]==_hash(T.PLAN)
    proofs = []
    start = process_time()
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    with S.C.speed.fast_court(),W.court(ready) as (a,cad):
        for item in audit["rows"]:
            c,i = cases[item["game"]],item["index"]
            seed = c["futures"][i]
            for role in T.ROLES:
                if item[role]["legal"]==item["base"]:
                    continue
                path = T.ROOT/f'branch-{c["index"]:02}-{role}-{i}.json.gz'
                assert audit["files"][path.name]==_hash(path)
                v = _read(path)
                src = A.grade_record(c["origin"],c["point"])
                t = v["cut"]["t"]
                tape = src["actions"][:t]+v["actual_suffix"]
                assert digest_json(tape[:t])==v["cut"]["prefix"]
                def rule(card,leg):
                    return A.DRAW(card if leg<=c["leg"] else dict(card,reply_seed=seed),leg)
                with patch.object(S.M.C.core,"draw",rule),S.C.NEAR.local.partner.enabled([]):
                    a.launch(src["shot"],card=src["card"])
                    a.partner.reset(seed=src["card"]["seed"])
                    guarded(a,cad)
                    for tick,u in enumerate(tape):
                        _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
                        assert not cap and (not done or tick+1==len(tape))
                    verify_clearance(a)
                    assert digest_json(a.events)==digest_json(v["events"])
                    assert digest_json(a.point_placements())==digest_json(v["placements"])
                    outcomes = rally_outcomes(a.events)
                    assert len(outcomes)==c["leg"]+2 and outcomes[-1]["reward"]==item[role]["legal"]
                    final = mujoco.MjData(cad.model)
                    final.qpos[:] = a.data.qpos
                    nearest = min(cad.distances(final,horizon=.025),default=None,key=lambda x:x[2])
                    clear = a.clearance_result()
                    assert clear["samples"] and not clear["penetration_samples"]
                    assert not nearest or nearest[2]>=-cad.tolerance
                    proofs.append(dict(file=path.name,controls=len(tape),actions=digest_json(tape),
                        paid=item[role]["legal"],same=item[role]["same"],clearance=clear,
                        final_m=nearest[2] if nearest else None))
                    print(path.name,len(tape),flush=True)
    _write(T.ROOT/"signed.json",dict(audit=_hash(T.ROOT/"audit.json"),verifier=_hash(Path(__file__)),
        proofs=proofs,controls=sum(v["controls"] for v in proofs),cpu=process_time()-start))


if __name__=="__main__":
    run()
