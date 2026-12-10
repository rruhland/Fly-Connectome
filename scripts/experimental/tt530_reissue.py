"""Independently score the record crossover and the largest fresh gain and regression."""
from pathlib import Path

from . import tt462_streak_witness as judge
from . import tt530_fresh_crossover as fresh
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def main():
    results = _read(fresh.ROOT/"results.json")["rows"]
    gain = max(results,key=lambda x:x["later"]-x["stock"])
    loss = min(results,key=lambda x:x["later"]-x["stock"])
    select = [(f"record-{r}", fresh.trial.ROOT/r/"streak-14-shadow.json.gz",
               _read(fresh.trial.PLAN),14) for r in fresh.trial.ROLES]
    for tag,row in (("gain",gain),("loss",loss)):
        for role in ("stock","shadow"):
            i = row["index"]
            select.append((f"fresh-{tag}-{role}",fresh.ROOT/f"streak-{i:02d}-{role}.json.gz",fresh.check(),i))
    docs={}
    T = fresh.trial.COURT.T
    with T.C.speed.fast_court(),judge.court(_read(T.C.NEAR.source.PLAN)["ready"]) as (arena,cad):
        for tag,src,plan,idx in select:
            g=_read(src)
            count=0
            proofs=[]
            for n,point in enumerate(g["points"]):
                card, shot = judge.required_serve(plan,idx,n)
                if (card,shot)!=(point["card"],point["shot"]):
                    raise ValueError("Incorrect serve")
                with T.C.NEAR.local.partner.enabled([]):
                    p=judge.replay_point(arena,cad,point,tag)
                if not p["clearance"]["clear"] or any(p[k+"_sha256"]!=digest_json(point[k]) for k in ("actions","events","placements")):
                    raise ValueError("Native signed-action reissue differs")
                count=judge.validate_record(p,point,count)["closing"]
                proofs.append(p)
            if count!=g["returns"]:
                raise ValueError("Independent counter disagrees")
            docs[tag]=dict(source=str(src),sha256=_hash(src),returns=count,proof=proofs)
    _write(fresh.trial.ROOT/"signed-reissue.json",docs)


if __name__=="__main__":
    main()
