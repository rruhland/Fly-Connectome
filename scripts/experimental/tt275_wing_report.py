"""Audit practice, targeted first offers, and complete independent reactive games."""

import argparse
from collections import Counter, defaultdict
from unittest.mock import patch
import numpy as np

from . import tt275_wing_exposure as run, tt37_joint_report as witness
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import paired_delta
from .tt19_view_full_game import digest_json
from .tt267_wing_curriculum import pairs


def receipt(path, cards, source, training=False):
    d = _read(path)
    if d["cards"]!=cards or len(d["rows"])!=len(cards) or d["carry_sha256"]!=_hash(source):
        raise ValueError(f"Incomplete or mismatched {path}")
    bank = _read(source)["rows"][-1]["memory"]["after"]
    for r in d["rows"]:
        if r["memory"]["before"]!=bank or not training and r["memory"]["after"]!=bank:
            raise ValueError(f"Memory history mismatch in {path}")
        bank=r["memory"]["after"]
    return d


def summarize(rows, *, expected_sides=None):
    opening = defaultdict(Counter)
    all_offers = defaultdict(Counter)
    scores = []
    no_open = 0
    for i,r in enumerate(rows):
        scores.append(r["score"]["learner"])
        delivered = r["placements"]["delivered"]
        no_open += not bool(delivered)
        if expected_sides is not None:
            side = expected_sides[i]
            x = opening[side]
            x["assigned"] += 1
            if delivered and delivered[0]["selected_sector"] == side:
                x["delivered_as_assigned"] += 1
                x["touched"] += bool(delivered[0]["near_contact"])
                x["paid"] += bool(delivered[0]["near_landed"])
        for o in delivered:
            cell = all_offers[o["selected_sector"]]
            cell["offered"] += 1
            cell["touched"] += bool(o["near_contact"])
            cell["paid"] += bool(o["near_landed"])
    return dict(assigned=len(scores),no_open=no_open,scores=scores,median=float(np.median(scores)),
                returned=sum(scores),at_least_5=sum(s>=5 for s in scores),at_least_15=sum(s>=15 for s in scores),
                actual_sectors=all_offers,first_offers=opening)


def first_match(a,b,side):
    oa = a["placements"]["delivered"]
    ob = b["placements"]["delivered"]
    if not oa or not ob:
        return "no_comparable_offer"
    oa,ob=oa[0],ob[0]
    if oa["selected_sector"]!=side or ob["selected_sector"]!=side:
        return "different_sector"
    if any(oa[key] != ob[key] for key in ("far_contact", "near_bounce", "receive_line")):
        return "different_arrival"
    return f"{int(bool(oa['near_landed']))}_to_{int(bool(ob['near_landed']))}"


def report():
    p=_read(run.PLAN)
    source=run.SOURCE
    tr=receipt(run.OUT,p["practice"],source,training=True)
    pre=receipt(run.ROOT/"before-probe.json.gz",p["probe"],source)
    post=receipt(run.ROOT/"after-probe.json.gz",p["probe"],run.OUT)
    normal=receipt(run.ROOT/"after-full.json.gz",p["assessment"],run.OUT)
    baseline=receipt(run.prior.ROOT/"carried.json.gz",p["assessment"],source)
    sides=lambda deck:[run.FAR.portfolio(c,0)[0]["sector"] for c in p[deck]]
    def delta(a,b):
        return paired_delta([s["score"]["learner"]-r["score"]["learner"] for r,s in zip(a,b,strict=True)])
    paired=[dict(id=c["id"],side=side,outcome=first_match(a,b,side)) for c,side,a,b in
            zip(p["probe"],sides("probe"),pre["rows"],post["rows"],strict=True)]
    results=dict(training=summarize(tr["rows"],expected_sides=sides("practice")), probe_pairs=paired,
                 pre=summarize(pre["rows"],expected_sides=sides("probe")),post=summarize(post["rows"],expected_sides=sides("probe")),
                 normal_before=summarize(baseline["rows"]),normal_after=summarize(normal["rows"]),
                 normal_paired=delta(baseline["rows"],normal["rows"]),
                 normal_shared=pairs(baseline,normal),
                 qualified={d:dict(candidates_tested=len(v), accepted=sum(a["supported"] for a in v),
                             without_legal_ball=sum(not a["legal"] for a in v)) for d,v in p["preparation"].items()})
    _write(run.ROOT/"results.json",results)


def replays():
    p=_read(run.PLAN)
    info=_read(run.ROOT/"results.json")
    observed=set()
    checked=[]
    for i,r in enumerate(info["probe_pairs"]):
        if r["outcome"] not in ("0_to_1","1_to_0") or (r["side"],r["outcome"]) in observed:
            continue
        observed.add((r["side"],r["outcome"]))
        for role in ("before-probe","after-probe"):
            d=_read(run.ROOT/(role+".json.gz"))
            row=d["rows"][i]
            with patch.object(witness,"arena",run.FAR.arena):
                proof=witness.replay_case(d["ready"],"random",p["probe"][i],row)
            if proof["event_sha256"]!=digest_json(row["events"]) or proof["clearance"]["penetration_samples"]:
                raise ValueError("Independent native replay or clearance failed")
            checked.append(dict(role=role,side=r["side"],outcome=r["outcome"],**proof))
    _write(run.ROOT/"witnesses.json",dict(checked=checked))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("report","replay"))
    args=p.parse_args()
    if args.stage=="report": report()
    else: replays()
