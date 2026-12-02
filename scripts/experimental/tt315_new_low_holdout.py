"""Select a previously unplayed right-low assessment by physical shot geometry only."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt311_low_practice_opponent as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt31_curriculum import card

ROOT=Path("artifacts/tt315_new_low_holdout")
PLAN=ROOT/"protocol.json"
SEED=315021226


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p["inputs"].items()):
            raise ValueError("Changed source for physical holdout")
        return p
    old=course.seal()
    p301=course.pool.seal(); p307=course.previous.seal()
    ref=course.pool.reference
    raw=course.pool.measured_launches(ref.FEEDS)
    _,_,used,deny,bounds,_=ref.candidate_pool()
    for c in (ref.checked()["assessment"]+p301["cards"]+p307["practice"]+p307["assessment"]+old["cards"]):
        deny.add(c["id"]);used.update([c["seed"],c["reply_seed"]])
    options=[i for i in course.pool.eligible(raw, deny, bounds) if i%2]
    rng=np.random.default_rng(SEED)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in used:
            continue
        used.add(s);return s
    ids=rng.choice(options,24,replace=False)
    cards=[dict(card(int(i),"full",j,seed()),opening="random",profile="reach",reply_seed=seed()) for j,i in enumerate(ids)]
    p=dict(old,seed=SEED,arms=["practice"],cards=cards,shots={str(i):course.pool.rotate(raw[i]) for i in ids},
           inputs=dict(old["inputs"], **{str(course.PLAN):_hash(course.PLAN),str(Path(course.__file__)):_hash(Path(course.__file__))}),
           purpose="24 new unfiltered measured openings and independent draws under the existing practice opponent. "
                   "Use every actual first inbound flight seen with the stationary arm through the complete right-low "
                   "interval; exclude solely by this predeclared geometric grade. No active policy plays a point "
                   "to select it. Save every invitation and failure. For evaluation later-game draws remain ordinary.")
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,p)
    return p


def run():
    p=seal()
    with patch.object(course,"ROOT",ROOT), patch.object(course,"seal",lambda:p):
        course.run("practice")
        course.report()
    evidence=_read(ROOT/"results.json")["practice"]
    selected=[r["id"] for r in evidence["rows"] if r["deep_interval"] and
              r["deep_interval"]["low"] and r["deep_interval"]["right"]]
    _write(ROOT/"held.json",dict(plan_sha256=_hash(PLAN),native_tape_sha256=_hash(ROOT/"practice.json.gz"),
                                  ids=selected,cards=[c for c in p["cards"] if c["id"] in selected],
                                  counts=evidence["counts"]))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","run"))
    if parser.parse_args().stage=="seal":
        seal()
    else:
        run()
