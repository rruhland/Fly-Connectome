"""Reissue two true missed-feedback rescues and the first loss on the final assigned starts."""
import os
from unittest.mock import patch

from . import tt462_streak_witness as witness
from . import tt594_live_credit as study
from .tt4_transfer_trial import _hash, _read, _write


def main():
    os.sched_setaffinity(0,{1})
    d=_read(study.ROOT/"matched-decisions.json")
    rows=[r for r in d["details"] if r["learner"]=="miss" and r["other"]=="reset" and r["changed_by_history"]]
    chosen=[r for r in rows if r["current"]==[False,True]]
    loss=next(r for r in rows if r["closing"] and r["current"]==[True,False])
    s=study.S.B.S
    ready=_read(s.C.NEAR.source.PLAN)["ready"]
    proofs=[]
    with (s.C.speed.fast_court(),witness.court(ready) as (arena,cad),s.C.NEAR.local.partner.enabled([]),
          patch.object(s.M.C.core,"draw",study.S.B.A.DRAW)):
        for row in [*chosen,loss]:
            i=row["index"]
            pair={}
            for role,f in (("reset",study.S.output("live",i,"reset")),("miss",study.path("miss","live",i))):
                game=_read(f)
                count=0
                records=[]
                for point in game["points"]:
                    proof=witness.replay_point(arena,cad,point,role)
                    count=witness.validate_record(proof,point,count)["closing"]
                    if not proof["clearance"]["clear"]:
                        raise ValueError("Articulated-body clearance failed on native reissue")
                    records.append(proof)
                if not game["complete"] or count!=game["returns"]:
                    raise ValueError("Unexpected native count")
                pair[role]=dict(count=count,proofs=records,source=_hash(f))
            proofs.append(dict(index=i,case=row["case"],comparison=row,roles=pair))
    _write(study.ROOT/"signed-miss-credit.json.gz",dict(rows=proofs,protocol=_hash(study.PLAN),near_actor=False,camera=False))
    print([(p["case"],[r["count"] for r in p["roles"].values()]) for p in proofs])


if __name__=="__main__":
    main()
