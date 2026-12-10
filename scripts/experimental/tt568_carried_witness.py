"""Verify the old and new direct arms on fresh opening 10632 across legitimate point wins."""
import os
from unittest.mock import patch

from . import tt568_full_streaks as study, tt462_streak_witness as native
from .tt4_transfer_trial import _read,_hash,_write


def main():
    os.sched_setaffinity(0,{2})
    plan=study.check()
    index=next(i for i,c in enumerate(plan["deck"]["assessment"]) if c["id"]==10632)
    S=study.S
    rows=[]
    with (S.C.speed.fast_court(),native.court(_read(S.C.NEAR.source.PLAN)["ready"]) as (arena,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,"draw",S.C.plan.DRAW)):
        for role in ("tt553","paired"):
            f=study.path("fresh",index,role)
            tape=_read(f)
            S.match.verify_stream(tape,plan["deck"],index)
            opening=0
            points=[]
            for source in tape["points"]:
                result=native.replay_point(arena,cad,source,role)
                credit=native.validate_record(result,source,opening)
                if not result["clearance"]["clear"]:
                    raise ValueError("Court clearance failed")
                opening=credit["closing"]
                points.append(dict(replay=result,credit=credit))
            if opening!=tape["returns"] or not tape["complete"]:
                raise ValueError("Native credit disagrees with the completed streak")
            rows.append(dict(role=role,source_sha256=_hash(f),earned=opening,points=points))
            print(role,opening,[(q["replay"]["id"],q["credit"]["reason"],q["replay"]["stats"]["near"],
                                 q["replay"]["stats"]["answered"]) for q in points],flush=True)
    _write(study.ROOT/"carried-10632-witness.json.gz",dict(protocol_sha256=_hash(study.PLAN),
           selection="Historical TT553 exceeded its previous verified 53 carried record on this prospectively assigned fresh start.",
           opening=10632,rows=rows))


if __name__=="__main__":
    main()
