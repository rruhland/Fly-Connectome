"""Recount each full streak and optionally verify the strongest realized candidate game."""
import argparse
import os
from collections import Counter
from statistics import NormalDist

import numpy as np

from . import tt519_fresh_replication as study
from . import tt462_streak_witness as judge
from . import tt507_phase_transfer as transfer
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def rows(role):
    plan=study.seal(); results=[]
    for i,card in enumerate(plan["assessment"]):
        p=study.ROOT/f"streak-{i:02d}-{role}.json.gz"
        r=_read(p)
        if r["protocol"]!=_hash(study.PLAN) or r["role"]!=role or not r["complete"]:
            raise ValueError("Streak incomplete or unassigned")
        study.court.match.verify_stream(r,plan,i)
        incoming=returned=answered=0; ends=Counter()
        for point in r["points"]:
            s=judge.native_stats(point["events"])
            judge.verify_draws(point["card"],point["placements"])
            c=judge.validate_record(dict(stats=s),point,returned)
            incoming+=s["far"]; answered+=s["answered"]; returned=c["closing"]; ends[c["reason"]]+=1
        if returned!=r["returns"] or ends["arm_fault"]!=1:raise ValueError("Arm streak disagrees")
        results.append(dict(index=i,id=card["id"],width=card["exposure"],offers=incoming,returns=returned,
                            answered=answered,ends=dict(ends),archive=p.name,sha256=_hash(p)))
    return results


def stats(raw):
    scores=np.array([r["returns"] for r in raw])
    legal=int(scores.sum()); answered=sum(r["answered"] for r in raw)
    p=answered/legal; z=NormalDist().inv_cdf(.975); u=z*z/legal
    h=z*np.sqrt((p*(1-p)+u/4)/legal)
    return dict(legal=legal,answered=answered,missed=legal-answered,median=float(np.median(scores)),
                zeros=int(sum(scores==0)),best=int(max(scores)),at_least_10=int(sum(scores>=10)),
                at_least_30=int(sum(scores>=30)),
                opponent_shot_wilson95=[max(0.,(p+u/2-h)/(1+u)),min(1.,(p+u/2+h)/(1+u))])


def report():
    data={k:rows(k) for k in ("incumbent","decision")}
    totals={role:stats(v) for role,v in data.items()}
    widths={role:{w:stats([r for r in v if r["width"]==w]) for w in ("compact","lateral")} for role,v in data.items()}
    matched=[]
    for a,b in zip(data["incumbent"],data["decision"],strict=True):
        matched.extend(transfer.exact_openings(_read(study.ROOT/a["archive"]),_read(study.ROOT/b["archive"])))
    diff=np.array([b["returns"]-a["returns"] for a,b in zip(data["incumbent"],data["decision"],strict=True)])
    pairs=dict(longer=int(sum(diff>0)),shorter=int(sum(diff<0)),equal=int(sum(diff==0)),
               legal_fingerprint_matches=len(matched),
               exact_repairs=sum(z["legal"]==[False,True] for z in matched),
               exact_losses=sum(z["legal"]==[True,False] for z in matched))
    out=dict(plan=_hash(study.PLAN),rows=data,totals=totals,width=widths,paired=pairs,
             uncertainty="Shot-level Wilson intervals; repeat shots within the same streak are correlated.")
    _write(study.ROOT/"results.json",out)
    return out


def verify(out):
    os.sched_setaffinity(0,{0})
    idx=max(range(24),key=lambda i:out["rows"]["decision"][i]["returns"])
    loser=min(range(24),key=lambda i:out["rows"]["decision"][i]["returns"]-out["rows"]["incumbent"][i]["returns"])
    sparse={}
    with judge.court(_read(study.stock.base.source.PLAN)["ready"]) as (arena,clear):
        for i in sorted({idx,loser}):
            for role in ("incumbent","decision"):
                tape=_read(study.ROOT/out["rows"][role][i]["archive"]); count=0; proof=[]
                for point in tape["points"]:
                    with study.stock.base.local.partner.enabled([]):
                        p=judge.replay_point(arena,clear,point,role)
                    count=judge.validate_record(p,point,count)["closing"]
                    if not p["clearance"]["clear"] or p["actions_sha256"]!=digest_json(point["actions"]):
                        raise ValueError("Native signed command or clearance mismatch")
                    proof.append(p)
                if count!=tape["returns"]:raise ValueError("Native count changed")
                sparse[f"{i}-{role}"]=proof
    _write(study.ROOT/"signed-replay.json",dict(longest=idx,largest_loss=loser,proof=sparse))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true");args=parser.parse_args()
    result=report()
    if args.verify:verify(result)
