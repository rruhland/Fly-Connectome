"""Reissue the strongest contrasting TT513 pupil outcomes without either pupil."""
from . import tt513_consistent_student as study
from .tt4_transfer_trial import _hash,_read,_write


def prove():
    p=study.teach.seal()
    rows=_read(study.ROOT/"results.json")["held"]["rows"]
    def difference(row):
        return row["roles"]["aligned"]["legal"]-row["roles"]["stock"]["legal"]
    idx={min(rows,key=difference)["index"],max(rows,key=difference)["index"]}
    witness=study.phase.incumbent.native
    out=[]
    with witness.court(p["ready"]) as (a,cad):
        for i in sorted(idx):
            roles={}
            for role in ("stock","aligned"):
                s=_read(study.path(i,role,False))
                study.match.verify_stream(s,p,i)
                reports=[]
                for g in s["points"]:
                    with study.base.local.partner.enabled([]):
                        proof=witness.replay_point(a,cad,g,role)
                    if not proof["clearance"]["clear"] or proof["stats"]["near"]!=len(g["counted_times"]):
                        raise ValueError("Independent score, geometry or contact replay disagrees")
                    reports.append(proof)
                roles[role]=reports
            out.append(dict(id=p["assessment"][i]["id"],index=i,roles=roles))
    _write(study.ROOT/"independent-native.json",dict(plan=_hash(study.teach.PLAN),rows=out))


if __name__=="__main__":
    prove()
