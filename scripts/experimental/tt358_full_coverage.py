"""Measure new full-point coverage against the established fixed-arm grid."""
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt352_high_learning as active
from . import tt354_shared_far_flight as faster
from . import tt330_pooled_coverage as prior
from . import tt307_physical_report as proof
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt358_full_coverage")
OLD=prior.new.ROOT/"pooled-stock.json"
ROLES=("frozen","ordinary-entry","live")


def condensed(games):
    offers=[(g["id"],q["xyz"],q["paid"]) for g in games for q in g["requests"] if q["delivery"]]
    scores=[g["score"][0] for g in games]
    grid=prior.area.analyze(prior.area.calibration(),offers,next(q for q in prior.area.GRIDS if q[0]=="standard"))
    faults=[dict(id=g["id"],leg=q["leg"],reason=q["outcome"]) for g in games for q in g["requests"] if not q["delivery"]]
    unbound=[dict(id=g["id"],leg=q["leg"]) for g in games for q in g["requests"] if q["delivery"] and q["xyz"] is None]
    return dict(grid=grid,starts=len(scores),paid=sum(scores),scored_offers=len(offers),median=float(np.median(scores)),
                survival={str(k):sum(s>=k for s in scores) for k in (1,5,15,30,100)},undelivered=faults,
                uncertified=unbound,unassigned_legal_feeds=[(g["id"],q) for g in games for q in g.get("unassigned_legal_feeds",[])],
                missing_unassigned_feed_audit=[g["id"] for g in games if "unassigned_legal_feeds" not in g])


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    old=_read(OLD); oldgames=[]; ids=set(); files={}
    folder,key=prior.new.SOURCES["stock"]
    previous=[(f,f.parent/"coverage"/f.name) for f in prior.prior.SOURCES]
    previous.append((folder/(key+".json.gz"),prior.new.ROOT/"stock.json.gz"))
    for source,archive in previous:
        if old['inputs'][str(source)]!={"tape":_hash(source),"replay":_hash(archive)}:
            raise ValueError("A previously released reference game changed")
        d=_read(archive);oldgames.extend(d["games"]);ids.update(g["id"] for g in d["games"])
    reference=condensed(oldgames)
    if reference["grid"]!=old["grids"]["standard"]:raise ValueError("Primary-location metric drifted")
    examined={};frozen=[]
    for role in ROLES:
        source=active.tape(role)
        d=active.finished(source,active.N)
        new=[]
        mode="ordinary" if role=="ordinary-entry" else "mixed"
        if {r["tt352"]["mode"] for r in d["rows"]}!={mode}:
            raise ValueError("Mismatched opponent replay law")
        with (active.opponent(mode),active.old.base.native.driver.enabled(),faster.enabled(Counter()),
              active.high.narrow.prior.centered(d["ready"]),closing(active.OP.arena()) as a):
            for card,row in zip(d["cards"],d["rows"],strict=True):
                f=ROOT/f'{role}-{card["id"]}.json.gz'
                if f.exists():
                    item=_read(f)
                    if item['source']!=_hash(source):raise ValueError("Source changed")
                else:
                    result=proof.proof_replay(a,card,row)
                    item=dict(source=_hash(source),game=result)
                    _write(f,item)
                new.append(item["game"])
                if role!="live":
                    if row["memory"]["before"]!=old["frozen_memory"] or row["memory"]["after"]!=old["frozen_memory"]:
                        raise ValueError("Cannot merge distinct frozen learners")
                    if card["id"] in ids:raise ValueError("Duplicate launch in pooled frozen groups")
                    ids.add(card["id"])
        if role!="live":frozen.extend(new)
        examined[role]=condensed(new)
        files[str(source)]=_hash(source)
        print(role,{k:examined[role][k] for k in ("starts","paid","scored_offers","median","uncertified")},flush=True)
    pooled=condensed(oldgames+frozen)
    _write(ROOT/"results.json",dict(old=_hash(OLD),new_sources=files,groups=examined,
                                    pooled_frozen_across_laws=pooled))
    print("pooled", {k:v for k,v in pooled["grid"].items() if k!="cells"},flush=True)


if __name__=="__main__":
    run()
