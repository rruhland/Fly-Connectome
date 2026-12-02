"""Re-aim the held physical opponent toward the left for an untrained-side comparison."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt311_low_practice_opponent as course, tt315_new_low_holdout as right
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt317_left_low_transfer")
PLAN=ROOT/"protocol.json"


def menu(card, leg, fallback=True):
    options=course.ORDINARY(card,leg,fallback)
    if leg:
        return options
    rng=np.random.default_rng([card["seed"],course.SEED])
    targets=[]
    for j in range(3):
        aim=rng.uniform(course.LOW,course.HIGH)
        aim[0]*=-1
        targets.append(dict(rank=j,sector="left",stratum="left_low_transfer",target=aim.tolist()))
    return targets+options[3:]


def seal():
    base=right.seal()
    p=dict(base,x=[-.45,-.24],arms=["practice"],
           inputs={**base["inputs"],str(right.PLAN):_hash(right.PLAN)},
           purpose="Same 24 unplayed-during-right-training source measurements, seeds and continuous proposed "
                   "depth/height/speed as TT315. Only change the lateral sign of the requested opening targets, "
                   "using the physically attained left sector gate. The far robot has to strike the ball. Require "
                   "the complete observed left-low corridor on the stationary measurement to enter the eligible "
                   "transfer cohort. No use of any near learner outcome or mirrored command. Later shots ordinary.")
    p["target_bounds"]=[[-course.HIGH[0],*course.LOW[1:]],[-course.LOW[0],*course.HIGH[1:]]]
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():
        if course.digest_json(p)!=course.digest_json(_read(PLAN)):
            raise ValueError("Existing side transfer assignment changed")
    else:
        _write(PLAN,p)
    return p


def run():
    p=seal()
    with (patch.object(course,"ROOT",ROOT),patch.object(course,"PLAN",PLAN),
          patch.object(course,"menu",menu),patch.object(course,"seal",lambda:p)):
        course.run("practice")
        course.report()
    doc=_read(ROOT/"results.json")
    counts=doc["practice"]["counts"]
    counts["in_left_band"]=counts.pop("right")
    rows=doc["practice"]["rows"]
    # TT311 calls its lateral-band test 'right'; here the explicitly assigned
    # band is LEFT. Convert the public report to an unambiguous study-specific label.
    result=[]
    for q in rows:
        s=q["deep_interval"]
        if s is not None:
            s["in_left_band"]=s.pop("right")
        result.append(q)
    _write(ROOT/"results.json",doc)
    ids=[r["id"] for r in result if r["deep_interval"] and r["deep_interval"]["in_left_band"] and r["deep_interval"]["low"]]
    _write(ROOT/"left-ledger.json",dict(plan_sha256=_hash(PLAN),tape_sha256=_hash(ROOT/"practice.json.gz"),
           rows=result,cards=[c for c in p["cards"] if c["id"] in ids],ids=ids))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","run"))
    if parser.parse_args().stage=="seal":seal()
    else:run()
