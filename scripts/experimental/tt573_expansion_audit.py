"""Verify the actual action coverage taught by expanded same-ball practice."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from . import tt573_expanded_course as course
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash


def audit(complete):
    plan=course.check()
    rows=[]
    missing=[]
    candidates=plan["practice"]
    if len({c["parent_id"] for c in candidates})!=len(candidates):
        raise ValueError("Repeated source streak")
    for c in candidates:
        paths=[course.dest(c,i) for i in range(len(plan["names"]))]
        if not all(p.exists() for p in paths):
            missing.append(c["index"])
            continue
        branches=[_read(p) for p in paths]
        if len({digest_json(b["cut"]) for b in branches})!=1:
            raise ValueError("Different observations across interventions")
        cut=branches[0]["cut"]
        source=_read(Path(c["origin"]))["points"][c["point"]]
        if digest_json(source["actions"][:cut["t"]])!=cut["prefix"]:
            raise ValueError("Different signed approach")
        choices=[]
        for i,b in enumerate(branches):
            if b["intent_index"]!=i or b["protocol"]!=_hash(course.PLAN) or b["case"]!=c["id"]:
                raise ValueError("Mismatched intervention")
            for log in b["command_trace"]:
                if log["issued"]!=b["actual_suffix"][log["t"]-cut["t"]]:
                    raise ValueError("Saved pupil command was not physically issued")
            actual=course.A.receipts.pair_result(b,c["leg"])
            if actual!=b["target"] or (b["scorable"] and actual["incoming"]!=c["arrival"]):
                raise ValueError("Mismatched physical receipt")
            choices.append(dict(scorable=b["scorable"],paid=bool(actual and actual["legal"]),
                                answered=bool(actual and actual["powered"]),following=bool(actual and actual["next_legal"]),
                                issued=len(b["command_trace"])))
        if c["origin_role"]=="tt553":
            expected=source["actions"][cut["t"]:cut["t"]+len(branches[0]["actual_suffix"])]
            if expected!=branches[0]["actual_suffix"]:
                raise ValueError("Reference no longer recreates the archived stock movement")
        rows.append(dict(id=c["id"], parent=c["parent_id"], group=c["lesson"], source=c["origin_role"],
                         width=c["width"], choices=choices))
    if complete and missing:
        raise ValueError(f"Missing enrolled cases {missing}")
    groups={}
    for group in ("all",*sorted({r["group"] for r in rows})):
        count=Counter()
        for r in rows:
            if group!="all" and r["group"]!=group:
                continue
            c=r["choices"];count["enrolled"]+=1
            if not all(a["scorable"] for a in c):
                count["unscorable"]+=1
                continue
            count["reference_paid"]+=c[0]["paid"]
            count["reference_fault"]+=not c[0]["paid"]
            count["newly_repairable"]+=not c[0]["paid"] and any(a["answered"] for a in c[1:])
            count["newly_repairable_and_following"]+=not c[0]["paid"] and any(a["answered"] and a["following"] for a in c[1:])
            count["previous_paid_vulnerable"]+=c[0]["paid"] and any(not a["paid"] for a in c[1:])
            count["new_option_trials"]+=len(c)-1
            count["verified_signed_optical_commands"]+=sum(a["issued"] for a in c)
        groups[group]=dict(count)
    if complete:
        _write(course.OUT/"independent-coverage.json",dict(protocol=_hash(course.PLAN), groups=groups, rows=rows,
            interpretation="Real native trials with unchanged physical approach. A case counts as newly repairable "
            "only if at least one alternative actually earned a physically answered legal return. Such existence "
            "requires choosing the proper movement and is not an autonomous game score."))
    print(groups,"pending",len(missing))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--complete",action="store_true")
    audit(parser.parse_args().complete)
