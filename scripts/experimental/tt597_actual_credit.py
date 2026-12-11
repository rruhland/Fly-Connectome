"""Compare full physical histories with and without newly observed fault labels."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch
import os

import numpy as np

from . import tt595_native_audit as audit, tt597_shared_live_feedback as study
from .tt4_transfer_trial import _hash, _read, _write

T = study.course
ROOT = study.ROOT


def path(role,i):
    return T.destination("live",i,"carry") if role == "full" else ROOT/f"no_faults-{i:03}.json.gz"


def report():
    rows, changes = [], []
    book=study.NoNewFaults(_read(T.BANK))
    for i in range(T.N):
        full, minus = [_read(path(role,i)) for role in ("full","minus")]
        if book.stamp()!=minus["initial"] or not full["complete"]:
            raise ValueError("Incorrect model at start")
        for q in minus["points"]:
            for e in q["feedback"]:
                book.ingest(e)
            if book.stamp()!=q["readout_after"]:
                raise ValueError("A target point failed to reconstruct its learned state")
        base=dict(points=minus["points"], returns=minus["metrics"]["score"])
        paired=audit.paired(base,full,"no_new_faults")
        for m in paired:
            if m["explore"][0] or m["explore"][1]:
                raise ValueError("Independently preassigned symmetric exploration disagreed at an identical clock")
        changes.extend(paired)
        rows.append(dict(i=i,full=full["returns"],minus=base["returns"],
            width=full["points"][0]["card"]["exposure"],native=minus["metrics"]["origins"],
            zero_labels_excluded=sum(e["value"]==0 and e["channel"] in ("next","legal")
                for q in minus["points"] for e in q["feedback"])))
    groups={}
    for key,subset in [("practice",rows[:T.PRACTICE]),("closing",rows[T.PRACTICE:])]:
        methods={}
        for role in ("full","minus"):
            scores=[r[role] for r in subset]
            methods[role]=dict(total=sum(scores),median=median(scores),zeros=scores.count(0),
                max=max(scores),atleast5=sum(s>=5 for s in scores),atleast10=sum(s>=10 for s in scores))
        wins=sum(r["full"]>r["minus"] for r in subset)
        losses=sum(r["full"]<r["minus"] for r in subset)
        pools={w:np.array([[r["full"],r["minus"]] for r in subset if r["width"]==w])
                   for w in {r["width"] for r in subset}}
        rng=np.random.default_rng(59745)
        sampled=np.concatenate([p[rng.integers(len(p),size=(20000,len(p)))]
                                 for w,p in sorted(pools.items())],axis=1)
        means=np.mean(sampled,axis=1);medians=np.median(sampled,axis=1)
        matches=[m for m in changes if m["closing"]==(key=="closing")]
        groups[key]=dict(**methods,wins=wins,losses=losses,ties=len(subset)-wins-losses,
            changed_episodes_on_common_ball=len({m["i"] for m in matches}),matched_decisions=len(matches),
            full_saves=sum(m["legal"]==[False,True] for m in matches),full_losses=sum(m["legal"]==[True,False] for m in matches),
            mean_difference_95=np.quantile(means[:,0]-means[:,1],[.025,.975]).tolist(),
            median_difference_95=np.quantile(medians[:,0]-medians[:,1],[.025,.975]).tolist())
    out=dict(protocol=_hash(study.PLAN),groups=groups,rows=rows,matched=changes,
        excluded=sum(r["zero_labels_excluded"] for r in rows),learned=len(book.history),stamp=book.stamp(),
        interpretation="Whole trajectories can differ after a movement. Only matched rows share a native incoming and identical signed prefix. "
                       "Rescues and harms refer only to that exact delivery. Closing intervals resample actual starts stratified by width, "
                       "conditional on the realized training history. Practice is descriptive because weights evolve.")
    _write(ROOT/"actual-credit.json",out)
    print(groups,flush=True)


def sign(core):
    os.sched_setaffinity(0,{core})
    result=_read(ROOT/"actual-credit.json")
    traces=[]
    for label,pattern in (("rescue",[False,True]),("loss",[True,False])):
        eligible=[m for m in result["matched"] if m["legal"]==pattern]
        if eligible:
            traces.append((label,next((m for m in eligible if m["closing"]),eligible[0])))
    s=T.F.S
    ready=_read(s.C.NEAR.source.PLAN)["ready"]
    proofs=[]
    with (s.C.speed.fast_court(),audit.W.court(ready) as (arena,cad),
          s.C.NEAR.local.partner.enabled([]),patch.object(s.M.C.core,"draw",T.F.A.DRAW)):
        for label,m in traces:
            pair={}
            for role in ("minus","full"):
                f=path(role,m["i"]);q=_read(f)
                n=0;streams=[]
                for point in q["points"]:
                    record=audit.W.replay_point(arena,cad,point,role)
                    n=audit.W.validate_record(record,point,n)["closing"]
                    if not record["clearance"]["clear"]:
                        raise ValueError("CAD clearance verification failed")
                    streams.append(record)
                score=q["metrics"]["score"] if role=="minus" else q["returns"]
                if n!=score:
                    raise ValueError("Native independently awarded count mismatch")
                pair[role]=dict(score=n,source=str(f),sha256=_hash(f),proof=streams)
            proofs.append(dict(label=label,selection=m,roles=pair))
    _write(ROOT/"signed-direct-credit.json.gz",dict(protocol=_hash(study.PLAN),near_actor=False,
                                                    camera=False,proofs=proofs))
    print([(z["label"],z["selection"]["total"]) for z in proofs],flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("report","sign"))
    cli.add_argument("--core",type=int,default=4)
    args=cli.parse_args()
    report() if args.mode=="report" else sign(args.core)
