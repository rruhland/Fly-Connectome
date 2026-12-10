"""Film the strongest complete TT556 gain and a paired fresh lateral regression."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import os

from . import tt556_relative_replication as D, tt556_signed_witness as Q
from . import tt482_comparison_film as film, tt462_streak_witness as native
from .tt4_transfer_trial import _read, _write, _hash

OUT=D.ROOT/"native-before-after.mp4"
PROOF=D.ROOT/"native-before-after.json"


def render(core):
    os.sched_setaffinity(0,{core});p=D.seal();S=D.S;r=_read(D.RESULT)
    audit=_read(Q.OUT)
    if audit["native_report_sha256"]!=_hash(D.RESULT):
        raise ValueError("Signed comparison no longer matches final scoring")
    eligible=[]
    def source(row,role):
        return (Path(p["prior_sources"][row["index"]]) if row["stage"]=="retention" and role=="stock"
            else D.path(row["stage"],row["index"],role))
    for stage in ("fresh","retention"):
        for candidate in r[stage]["rows"]:
            row=dict(candidate,stage=stage)
            if row["delta"] is None:continue
            A=[_read(source(row,role))for role in ("stock","learned")]
            if all(d["complete"] and len(d["points"])==1 for d in A):eligible.append((row,A))
    best,A=max(eligible,key=lambda v:v[0]["delta"])
    losses=[(q,d)for q,d in eligible if q["stage"]=="fresh" and q["width"]=="lateral" and q["delta"]<0]
    show=[(best,A)] if best["delta"]>0 else []
    if show and losses:show.append(min(losses,key=lambda v:v[0]["delta"]))
    if not show:raise ValueError("No confirmed material paired advantage to film")
    rec=[];cases=[];checks=[]
    for row,roles in show:
        cases.append(row["id"])
        for role,title,d in zip(("stock","learned"),("base","trained"),roles,strict=True):
            q=d["points"][0]
            rec.append(dict(id=row["id"],role=title,value=d["returns"],
                 points=[dict(shot=q["shot"],card=q["card"],game=q)]))
            checks.append(dict(id=row["id"],role=role,seconds=q.get("physical_s",q["terminal"]["time"]),
                               stage=row["stage"],exact_tape_sha256=_hash(source(row,role)),expected=d["returns"]))
    with (S.C.speed.fast_court(),patch.object(film.study.c,"rival",S.C.NEAR.local.partner),
          patch.object(native.motor,"draw",S.C.plan.DRAW)):
        film.render_pairs(rec,cases,OUT,("Original TT503","Frozen relative pupil"),PROOF,_hash(D.RESULT))
    v=_read(PROOF)
    _write(PROOF,dict(v,source_plan_sha256=_hash(D.PLAN),independent_prior_witness_sha256=_hash(Q.OUT),
        displayed_tapes=checks,selection="Largest complete single-point gain and largest fresh lateral loss. Verified native signed visual replays, not live actor retest. Ball clocks and legal counts read from actual logged official events. Side ended frames held only while the other physical point continues."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--core",type=int,default=0);render(p.parse_args().core)
