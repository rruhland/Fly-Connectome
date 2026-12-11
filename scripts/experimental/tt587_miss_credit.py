"""Test the optical ranking of sixteen equally unrewarded movements against every held arrival."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt587_motor_discovery as course
from .tt4_transfer_trial import _read, _write, _hash

ROOT = course.ROOT/"miss-credit"
PLAN = ROOT/"protocol.json"


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        return _read(PLAN)
    p = course.seal()
    src = next(i for i,c in enumerate(p["develop"]) if c["id"]==12432)
    bank = [_read(course.file("practice",src,"search",j)) for j in range(16)]
    if any(z["legal"] for z in bank):
        raise ValueError("Need all sixteen previous attempts to have exactly zero legal reward")
    quality = [z["quality"] for z in bank]
    winner = int(np.argmax(quality))
    if winner!=4:
        raise ValueError("Optical winner differs from original warm proposal")
    plan = dict(source=_hash(Path(__file__)),prior=_hash(course.PLAN),donor=src,winner=winner,quality=quality,
                held=p["held"],laws=[z["law"] for z in bank],scope="Post-hoc attribution of the already observed failed-donor transfer. "
                "Test all sixteen actually unreinforced fields from that donor on all six previously reported held arrivals. "
                "Compare strict physical success with the average under a uniform draw from the same failed donor bank. "
                "This is mechanistic attribution on the existing six, not a new fresh-population replication.")
    _write(PLAN,plan)
    return plan


def acquire(core,part,parts):
    p=seal()
    a=course.history.A
    a.S.C.worker([core])
    for i,c in enumerate(p["held"]):
        if i%parts!=part:
            continue
        base=_read(course.history.dest(c,0))
        with patch.object(a.S.M.C.core,"draw",a.DRAW),a.S.C.NEAR.local.partner.enabled([]):
            snap=a.snapshot(c)
            for j,law in enumerate(p["laws"]):
                f=ROOT/f"{i:02d}-{j:02d}.json.gz"
                if f.exists():
                    continue
                if j==p["winner"]:
                    original=_read(course.file("held",i,"warm",3))
                    if original["source"]!=12432 or original["law"]!=law:
                        raise ValueError("Fourth suggestion did not come from this optical ranking")
                    trial=original["trial"]
                else:
                    with patch.object(a.skill,"direct",course.Feedback(law)):
                        trial=a.branch(c,"paired",None,{"paired":None},snap)
                if trial["cut"]!=base["cut"] or trial["unresolved"] or not trial["target"]:
                    raise ValueError("Could not adjudicate the allocated action")
                target=trial["target"]
                same=trial["scorable"] and target["incoming"]==base["target"]["incoming"]
                _write(f,dict(id=c["id"],sample=j,exact=same,paid=target["legal"],powered=target["powered"],
                              following=target["next_legal"],trial=trial,protocol=_hash(PLAN)))
            print(c["id"],"all 16 previous failed laws tested",flush=True)


def report():
    p=seal()
    rows=[[_read(ROOT/f"{i:02d}-{j:02d}.json.gz") for j in range(16)] for i in range(6)]
    actual=np.array([[v["paid"] and v["exact"] for v in r] for r in rows])
    result=dict(exact_trials=sum(v["exact"] for r in rows for v in r),
                physically_paid_unmatched=sum(v["paid"] and not v["exact"] for r in rows for v in r),
                paid_by_field=actual.sum(axis=0).tolist(),paid_by_case=actual.sum(axis=1).tolist(),
                earned_quality_rank=p["winner"],top_field_held_paid=int(actual[:,p["winner"]].sum()),
                expected_held_paid_if_one_uniform_failed_field=float(actual.sum()/16),
                ranked_pool_fraction_at_least_as_good=float(np.mean(actual.sum(axis=0)>=actual[:,p["winner"]].sum())))
    _write(ROOT/"results.json",result)
    print(result)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("seal","acquire","report"))
    cli.add_argument("--core",type=int,default=0);cli.add_argument("--part",type=int,default=0);cli.add_argument("--parts",type=int,default=2)
    a=cli.parse_args()
    acquire(a.core,a.part,a.parts) if a.stage=="acquire" else globals()[a.stage]()
