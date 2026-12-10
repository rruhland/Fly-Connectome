"""Verify pivotal scored learner-body and teaching contrasts without a near actor."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import os

from . import tt559_learner_body as R, tt559_direct_transfer as F
from . import tt559_fresh_games as G, tt462_streak_witness as W
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import guarded,verify_clearance

OUT=R.ROOT/"signed-physical-witness.json"


def run(core):
    os.sched_setaffinity(0,{core})
    d=R.seal();p=_read(R.RESULT);h=_read(F.RESULT);S=R.S
    pending=[]
    def counterpart(r,role,reason):
        c=next(q for q in d["cases"]if q["id"]==r["id"])
        f=F.result_path(c) if role=="direct" else R.path(c,role)
        pending.append((c["id"],c["leg"],"original_TT553",reason,Path(c["source"]),R.first_arrival(c)))
        pending.append((c["id"],c["leg"],role,reason,f,_read(f)))
    for r in p["rows"]:
        if r["known_regression"]:counterpart(r,"fallback","known_stock_restoration")
    c=next((r for r in p["rows"] if not r["known_regression"] and "half" in r["roles"]
            and r["roles"]["half"]["advantage"]==1),None)
    if c:counterpart(c,"half","first achieved new teaching return")
    for sign in (1,-1):
        a=next((r for r in h["rows"]if r["advantage"] is not None and r["advantage"]*sign>0),None)
        if a:counterpart(a,"direct","held direct improvement" if sign>0 else "held direct cost")
    if G.RESULT.exists():
        panel=_read(G.RESULT)
        for s in (1,-1):
            others=[r for r in panel["rows"] if r["delta"]is not None and s*r["delta"]>0]
            if not others:continue
            r=max(others,key=lambda v:s*v["delta"])
            i=next(i for i,v in enumerate(G.seal()["assessment"]) if v["id"]==r["id"])
            for role in ("learner","advanced"):
                f=G.path(i,role)
                for z in _read(f)["points"]:
                    pending.append((r["id"],0,role,"fresh whole-streak gain" if s>0 else "fresh whole-streak loss",f,z))
    out=[];ready=_read(S.C.NEAR.source.PLAN)["ready"]
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,"draw",S.C.plan.DRAW)):
        for id_,leg,role,reason,source,z in pending:
            card=z["card"];a.launch(z["shot"],card=card);a.partner.reset(seed=card["seed"]);guarded(a,cad)
            for i,u in enumerate(z["actions"]):
                _,_,done,cap,_=a.exchange(u,S.MP.FAR_COMMAND)
                if (done or cap) and i+1<len(z["actions"]):raise ValueError("Different native physical terminal")
            es=a.events;pl=a.point_placements();verify_clearance(a)
            if any(digest_json(v)!=digest_json(z[k])for k,v in (("events",es),("placements",pl))):
                raise ValueError(f"Independent signed events changed at {id_}/{role}")
            r=R.R.pair_result(dict(events=es,placements=pl),leg)
            out.append(dict(id=id_,leg=leg,role=role,reason=reason,source=str(source),sha256=_hash(source),
                physically_played_span_complete=bool(done),official=r,CAD=a.clearance_result(),
                commands=len(z["actions"]),physical_s=float(a.data.time)))
    _write(OUT,dict(protocol_sha256=_hash(R.PLAN),direct_sha256=_hash(F.RESULT),physical_replay_only=True,
                    verified=out))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--core",type=int,default=0);run(p.parse_args().core)
