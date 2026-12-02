"""Test both learned checkpoints on every independently commissioned untrained-side opening."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt314_low_course as trainer, tt317_left_low_transfer as side
from .tt4_transfer_trial import _hash, _read, _write

ROOT=side.ROOT
PLAN=ROOT/"assessment-plan.json"
BANKS={"before":trainer.SOURCE,"after":trainer.tape("live")}


def seal():
    p=side.seal();subset=_read(ROOT/"left-ledger.json")
    trainer.completed("live",trainer.PLAN)
    if subset["plan_sha256"]!=_hash(side.PLAN) or subset["tape_sha256"]!=_hash(ROOT/"practice.json.gz"):
        raise ValueError("Stationary evidence changed")
    plan=dict(assessment=subset["cards"],shots=p["shots"],ready=p["ready"],cap=trainer.game.CAP,
              inputs={str(f):_hash(f) for f in (side.PLAN,ROOT/"left-ledger.json",*BANKS.values(),
                      *(trainer.game.weights(src) for src in BANKS.values()))},
              scope="All left-low qualifying arrivals, before and after practice entirely on the other side, "
                    "same verified ordinary model, frozen on each assessment point.")
    if PLAN.exists():
        if trainer.digest_json(plan)!=trainer.digest_json(_read(PLAN)):
            raise ValueError("Existing assessment changed")
    else:
        _write(PLAN,plan)
    return plan


def play(role):
    plan=seal()
    game=trainer.game
    def measurements(path):
        if Path(path)!=game.FEEDS:
            raise ValueError("Wrong recording source")
        return {int(k):v for k,v in plan["shots"].items()}
    with (patch.object(game.MP,"measured_launches",measurements),patch.object(game,"checked",lambda:plan),
          patch.object(game.opponent,"portfolio",side.menu)):
        game.evaluate(role=role,plan=PLAN,path=ROOT/(role+".json.gz"),source=BANKS[role],
                      draw_count=len(plan["assessment"]))


def report():
    plan=seal();out={};stationary=_read(ROOT/"practice.json.gz")
    reference={r["card"]["id"]:r for r in stationary["rows"]}
    for role,src in BANKS.items():
        d=_read(ROOT/(role+".json.gz"));bank=_read(src)["rows"][-1]["memory"]["after"]
        if (d["cards"]!=plan["assessment"] or d["plan_sha256"]!=_hash(PLAN) or d["carry_sha256"]!=_hash(src) or
            d["checkpoint_sha256"]!=_hash(trainer.game.weights(ROOT/(role+".json.gz")))):
            raise ValueError("Wrong assessment or checkpoint")
        rows=[]
        for c,r in zip(d["cards"],d["rows"],strict=True):
            if r["memory"]["before"]!=bank or r["memory"]["after"]!=bank or r["shot"]!=plan["shots"][str(c["id"])]:
                raise ValueError("Assessment changed state or shot")
            opening=next((o for o in r["placements"]["delivered"] if o["leg"]==0),None)
            hit=opening and opening["near_contact"]
            counts=Counter()
            for leg,q in enumerate(r["placements"]["requested"]):
                stop=r["placements"]["requested"][leg+1]["time_s"] if leg+1<len(r["placements"]["requested"]) else np.inf
                feed=any(e["kind"]=="legal_return" and e["side"]==1 and q["time_s"]<=e["time"]<stop for e in r["events"])
                delivered=any(o["leg"]==leg for o in r["placements"]["delivered"])
                counts["far_failure"]+=feed and not delivered
                counts["no_feed"]+=not feed
            rows.append(dict(id=c["id"],exact=trainer.exact_first(r,reference[c["id"]]),
                             paid=bool(opening and opening["near_landed"]),contact=hit["ball"] if hit else None,
                             reply=any(o["leg"]==1 for o in r["placements"]["delivered"]),
                             own=r["score"]["learner"],far=r["score"]["opponent"],undelivered=counts))
        out[role]=rows
    _write(ROOT/"learning-results.json",out)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","before","after","report"))
    k=parser.parse_args().stage
    if k=="seal":seal()
    elif k=="report":report()
    else:play(k)
