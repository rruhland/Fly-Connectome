"""Verify the longest learned transfer point and its two controls under TT478."""
from . import tt487_teacher_residual as study, tt462_streak_witness as witness
from .tt4_transfer_trial import _hash,_read,_write


def main():
    plan=study.seal()
    scores=_read(study.ROOT/"results.json")["held"]["rows"]
    idx=max(range(len(scores)),key=lambda i:scores[i]["roles"]["residual"]["legal"])
    c=plan["held"][idx]
    if scores[idx]["id"]!=c["id"]:raise ValueError("Result outside sealed order")
    proofs={}
    with witness.court(_read(study.source.PLAN)["ready"]) as (arena,clear):
        for role in ("direct","raw","residual"):
            path=study.ROOT/f"held-{c['id']}-{role}.json.gz"
            r=_read(path)
            row=dict(card=c,shot=plan["shots"][str(c["id"])],actions=r["commands"],events=r["events"],placements=r["placements"])
            with study.local.partner.enabled([]):
                proof=witness.replay_point(arena,clear,row,role)
            if not proof["clearance"]["clear"] or proof["stats"]["near"]!=r["summary"]["legal"]:
                raise ValueError("Independent clearance or score failed")
            proofs[role]=dict(tape_sha256=_hash(path),proof=proof)
    _write(study.ROOT/"native-best.json",dict(plan=_hash(study.PLAN),id=c["id"],roles=proofs))


if __name__=="__main__":main()
