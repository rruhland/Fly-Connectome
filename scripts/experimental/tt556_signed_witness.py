"""Exact signed native replay of the largest complete-game advantage and regression."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import os
from . import tt556_relative_replication as D, tt462_streak_witness as W
from .tt4_transfer_trial import _hash, _read, _write

OUT=D.ROOT/"signed-extremes.json"


def run(core):
    os.sched_setaffinity(0,{core})
    p=D.seal();r=_read(D.RESULT);S=D.S
    cases=[dict(q,stage=s) for s in ("fresh","retention") for q in r[s]["rows"] if q["delta"] is not None]
    selected={}
    def add(q,reason):
        row=selected.setdefault((q['stage'],q['id']),dict(q,reasons=[]))
        row['reasons'].append(reason)
    worst=min(cases,key=lambda q:q["delta"]);best=max(cases,key=lambda q:q["delta"])
    if best["delta"]>0:add(best,"largest complete gain")
    if worst["delta"]<0:add(worst,"largest complete regression")
    for direction in ([False,True],[True,False]):
        r0=next((q for q in cases if q['stage']=='fresh' and any(
             z['legal']==direction and z['answered'][direction.index(True)]
             for z in q['paired']['exact_receipts'])),None)
        if r0:add(r0,"first exact answered new legal receive" if direction[1] else "first exact formerly paid receive lost")
    result=[];ready=_read(S.C.NEAR.source.PLAN)["ready"]
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,"draw",S.C.plan.DRAW)):
        for q in selected.values():
            stage,i=q["stage"],q["index"];R=[]
            for role in ("stock","learned"):
                path=Path(p["prior_sources"][i]) if stage=="retention" and role=="stock" else D.path(stage,i,role)
                row=_read(path);count=0;points=[]
                for x in row["points"]:
                    proof=W.replay_point(a,cad,x,role)
                    if not proof["clearance"]["clear"]:raise ValueError('Independent court pose not clear')
                    count=W.validate_record(proof,x,count)["closing"]
                    points.append(proof)
                if count!=row["returns"]:raise ValueError("Signed native streak changed reached score")
                R.append(dict(role=role,source=str(path),source_sha256=_hash(path),points=points,earned=count))
            result.append(dict(id=q["id"],stage=stage,width=q["width"],paired=q["paired"],
                               stage_delta=q["delta"],trajectory=q["trajectory"],roles=R,reasons=q["reasons"]))
    _write(OUT,dict(protocol_sha256=_hash(D.PLAN),native_report_sha256=_hash(D.RESULT),signed_native_cases=result,
                    camera_used=False,near_actor_used=False))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--core",type=int,default=0);run(p.parse_args().core)
