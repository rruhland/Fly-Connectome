"""Reissue the largest saved zero and largest shortened prior streak independently."""
from pathlib import Path

from . import tt503_factored_servo as study
from .tt4_transfer_trial import _hash, _read, _write


def main():
    inc=study.incumbent
    folder=study.ROOT/"retention"
    held=inc.seal()
    results=_read(folder/"results.json")
    old=results["prior_scores"]
    new=results["candidates"]["phased"]["values"]
    save=max((i for i in range(len(old)) if not old[i] and new[i]),key=lambda i:new[i])
    loss=min(range(len(old)),key=lambda i:new[i]-old[i])
    proofs={}
    with inc.native.court(_read(study.base.source.PLAN)["ready"]) as (arena,cad):
        for i in (save,loss):
            roles={}
            for role,root in (("residual",inc.ROOT),("phased",folder)):
                f=root/f"streak-{i:02d}-{role}.json.gz"
                tape=_read(f)
                inc.match.verify_stream(tape,held,i)
                count=0
                points=[]
                for j,row in enumerate(tape["points"]):
                    c,s=inc.native.required_serve(held,i,j)
                    if row["card"]!=c or row["shot"]!=s:
                        raise ValueError("New service differs")
                    with study.base.local.partner.enabled([]):
                        proof=inc.native.replay_point(arena,cad,row,role)
                    checked=inc.native.validate_record(proof,row,count)
                    if not proof["clearance"]["clear"]:
                        raise ValueError("Clearance failed")
                    count=checked["closing"]
                    points.append(proof)
                if count!=tape["returns"]:
                    raise ValueError("Earned count mismatch")
                roles[role]=dict(legal=count,points=points,source_hash=_hash(f))
            proofs[str(held["assessment"][i]["id"])]=roles
    _write(folder/"native-pairs.json",dict(selected="largest repaired original zero and largest loss on all 24 prior starts",
        indices=[save,loss],results_hash=_hash(folder/"results.json"),roles=proofs))


if __name__=="__main__":
    main()
