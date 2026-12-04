"""Recount the paid impulses and check whether earlier direct-arm skills survive."""
from argparse import ArgumentParser
from collections import Counter
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt483_score as scorer, tt484_recovery_coaching as study
from .tt4_transfer_trial import _read, _write, _hash


def acquisition(plan):
    samples=[]
    for card in plan["practice"]:
        clean,shifted=(_read(study.ROOT/f"lesson-{card['id']}-{name}.json.gz") for name in ("clean","disturbed"))
        until=min(len(clean["demo"]),len(shifted["demo"]))
        windows=shifted["scheduled"]
        first=min(windows,default=until)
        actual=[]
        if first+5<until:
            for i in range(first+1,first+6):
                a,b=(np.array(z["demo"][i]["q"])[:5] for z in (clean,shifted))
                actual.append(float(max(abs(a-b))))
        clean_scores, shifted_scores=(sum(e["kind"]=="legal_return" and e["side"]==1 for e in z["events"])-int(
            any(e["kind"]=="legal_return" and e["side"]==1 for e in z["events"])) for z in (clean,shifted))
        samples.append(dict(id=card["id"],before_first_disturbance_equal=all(
            clean["demo"][t]["u"]==shifted["demo"][t]["u"] for t in range(min(until,first))),
            largest_first_five_clock_joint_error_rad=max(actual,default=None),clean_returns=clean_scores,
            disturbed_returns=shifted_scores,scheduled_clocks=len(windows)))
    if not all(s["before_first_disturbance_equal"] for s in samples):
        raise ValueError("Practice diverged before the first perturbation")
    return samples


def retention(core):
    plan=study.seal()
    old=_read(study.parent.PLAN)
    study.source.motor.worker([core])
    for c in old["assessment"]:
        for role in ("clean","disturbed"):
            dest=study.ROOT/f"retained-{c['id']}-{role}.json.gz"
            if dest.exists():continue
            with patch.object(study.source,"far",study.parent.partner), patch.object(study.course.actor,"Player",study.parent.Player):
                row=study.course.native(c,old["shots"][str(c["id"])],study.ROOT/f"{role}.npz")
            _write(dest,dict(card=c,role=role,plan=_hash(study.PLAN),summary=row["summary"],events=row["record"]["events"],
                             placements=row["record"]["placements"],actions=row["record"]["actions"]))


def describe(rows,source,other):
    changes=Counter()
    for row in rows:
        diff=row["roles"][other]["legal"]-row["roles"][source]["legal"]
        changes["improved" if diff>0 else "shortened" if diff<0 else "unchanged"]+=1
    return dict(changes)


def report():
    plan=study.seal()
    held=scorer.tally(study.ROOT,plan["held"],("direct","carried","clean","disturbed"),"held")
    old=_read(study.parent.PLAN)
    kept=scorer.tally(study.ROOT,old["assessment"],("clean","disturbed"),"retained")
    older=_read(study.parent.ROOT/"results.json")["assessment"]
    for row,original in zip(kept["rows"],older["rows"],strict=True):
        if original["id"]!=row["id"]:raise ValueError("Mismatched retention assignment")
        row["roles"]["carried"]=original["roles"]["carried"]
    _write(study.ROOT/"results.json",dict(held=held,retention=kept,practice=acquisition(plan),
           held_delta=describe(held["rows"],"clean","disturbed"),
           retention_against_entrance={r:describe(kept["rows"],"carried",r) for r in ("clean","disturbed")}))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("retention","report"))
    parser.add_argument("--core",type=int,default=1)
    args=parser.parse_args()
    retention(args.core) if args.mode=="retention" else report()
