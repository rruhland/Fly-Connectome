"""Reissue the independent camera-only arm's largest gain and loss alongside stock."""
from pathlib import Path

from . import tt462_streak_witness as judge
from . import tt534_independent as exam
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json


def main():
    T=exam.visual.COURT.T
    plan=exam.seal()
    rows=_read(exam.ROOT/"results.json")["rows"]
    selection={"gain":max(rows,key=lambda v:v["visual"]-v["stock"]),
               "loss":min(rows,key=lambda v:v["visual"]-v["stock"])}
    reports={}
    with T.C.speed.fast_court(),judge.court(_read(T.C.NEAR.source.PLAN)["ready"]) as (arena,cad):
        for tag, row in selection.items():
            pair={}
            for role in ("stock","shadow"):
                f=exam.ROOT/f"streak-{row['index']:02d}-{role}.json.gz"
                tape=_read(f)
                points=[]
                score=0
                for n,point in enumerate(tape["points"]):
                    if judge.required_serve(plan,row["index"],n) != (point["card"],point["shot"]):
                        raise ValueError("Different enrolled serve")
                    with T.C.NEAR.local.partner.enabled([]):
                        p=judge.replay_point(arena,cad,point,role)
                    if not p["clearance"]["clear"] or any(p[k+"_sha256"]!=digest_json(point[k])
                                                         for k in ("events","placements","actions")):
                        raise ValueError("Changed court in native replay")
                    score=judge.validate_record(p,point,score)["closing"]
                    points.append(p)
                if score!=tape["returns"]:
                    raise ValueError("Streak did not reproduce")
                pair[role]=dict(returns=score,tape_sha256=_hash(f),points=points)
            reports[tag]=dict(id=row["id"],roles=pair)
    _write(exam.ROOT/"native-witness.json",dict(protocol=_hash(exam.PLAN),selected_after_scoring=True,pairs=reports))


if __name__=="__main__":
    main()
