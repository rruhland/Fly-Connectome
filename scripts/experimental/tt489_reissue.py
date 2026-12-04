"""Replay the highest-scoring acquired direct streak independently of all near actors."""
from . import tt489_direct_streaks as study
from .tt4_transfer_trial import _hash, _read, _write


def main():
    plan=study.seal()
    rows=_read(study.ROOT/"results.json")["rows"]
    idx=max(range(len(rows)),key=lambda i:rows[i]["roles"]["residual"]["returns"])
    proofs={}
    with study.native.court(_read(study.student.source.PLAN)["ready"]) as (arena,cad):
        for role in study.ROLES:
            src=study.ROOT/f"streak-{idx:02d}-{role}.json.gz"
            stream=_read(src)
            count=0
            points=[]
            for j,p in enumerate(stream["points"]):
                c,s=study.native.required_serve(plan,idx,j)
                if p["card"]!=c or p["shot"]!=s:raise ValueError("Wrong physical service")
                with study.student.local.partner.enabled([]):
                    proof=study.native.replay_point(arena,cad,p,role)
                receipt=study.native.validate_record(proof,p,count)
                if not proof["clearance"]["clear"]:raise ValueError("Geometry check failed")
                count=receipt["closing"]
                points.append(proof)
            if count!=rows[idx]["roles"][role]["returns"]:raise ValueError("Changed streak")
            proofs[role]=dict(count=count,tape=_hash(src),points=points)
    _write(study.ROOT/"native-best.json",dict(plan=_hash(study.PLAN),id=rows[idx]["id"],roles=proofs))


if __name__=="__main__":main()
