"""Continue the same earned arm memory until one full learned archive has turned over."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt287_ordinary_cell_learning as prior
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows
from .tt111_course_report import paired_delta

ROOT = Path("artifacts/tt291_full_memory_course")
PLAN = ROOT / "protocol.json"
LIVE = ROOT / "live.json.gz"
RESERVE = prior.ROOT / "next-reserve.json"


def additions(rows):
    return sum(r["planner"].get("credited_fragments", 0) for r in rows)


def seal():
    first = _read(prior.LIVE)
    entry = _read(prior.SOURCE)["rows"][-1]["memory"]["after"]
    permit = _read(RESERVE)
    deck = _read(prior.PLAN)["practice"][len(first["rows"]):]
    if [c["id"] for c in deck] != _read(prior.BOUNDARY)["unused_reserve_ids"] or deck != permit["practice"]:
        raise ValueError("Continuation must use every unused earlier card in its existing order")
    if set(c["id"] for c in deck) & set(c["id"] for c in permit["assessment"]):
        raise ValueError("Overlap with fresh held roster")
    cfg = dict(practice=deck,assessment=permit["assessment"],capacity=entry["rows"],
               already_acquired=additions(first["rows"]),
               source_sha256=_hash(prior.LIVE), source_weights=_hash(prior.weights(prior.LIVE)),
               ancestor_sha256=_hash(prior.SOURCE), reserve_sha256=_hash(RESERVE),
               intended="One continuous ordinary course, fixed body and fully expanded opponent. Beginning at the "
                        "actual TT287 exit, use its unused ordered practice suffix. Stop at the first natural point "
                        "boundary where the number of genuinely rewarded fragments acquired on the expanded course "
                        "equals or exceeds the real learned archive capacity, or at reserve exhaustion. Report overshoot. "
                        "Compare the middle and final banks, with no reward writes, on the same twelve newly assigned "
                        "physical starts. One repaid trajectory may change later opponents; report true shared offers, "
                        "both win/loss directions and robustness to removing the largest difference.")
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and cfg != _read(PLAN):
        raise ValueError("Sealed assignment changed")
    _write(PLAN,cfg)


def checked():
    cfg = _read(PLAN)
    if cfg["source_sha256"] != _hash(prior.LIVE) or cfg["source_weights"] != _hash(prior.weights(prior.LIVE)):
        raise ValueError("Training entrance changed")
    return cfg


def train():
    cfg = checked()
    deck = cfg["practice"]
    rows = _read(LIVE)["rows"] if LIVE.exists() else []
    count = cfg["already_acquired"] + additions(rows)
    original = prior.MP.play

    def play(*args, **kwargs):
        nonlocal count
        if count >= cfg["capacity"]:
            raise prior.DoseBoundary
        trace = prior.active.Trace(args[0])
        with patch.object(args[0], "_contacts", trace.capture):
            row = original(*args, **kwargs)
        info = prior.resolved(row)
        row["tt278"] = trace.result(row["placements"], row["events"])
        if len(row["tt278"]) != info["legal_offers"]:
            raise ValueError("Lost actual delivery")
        count += additions([row])
        row["tt291"] = dict(**info, cumulative_since_original=count)
        print(args[7]["id"], row["score"]["learner"], row["score"]["opponent"], count,flush=True)
        return row

    args = Namespace(n=len(deck), mode="live", deck="practice", cap=prior.CAP, feeds=prior.FEEDS,resume=LIVE.exists())
    if count < cfg["capacity"] and len(rows) < len(deck):
        try:
            with (patch.object(prior.GAME,"full",prior.opponent), patch.object(prior.MP,"play",play),
                  patch.object(prior.COURSE, "_checkpoint_writer", lambda _: prior.CourseGzip())):
                prior.GAME.evaluate(args, prior.LIVE, PLAN, LIVE, "full", prior.ContinuePlayer)
        except prior.DoseBoundary:
            pass
    archive = _read(LIVE)
    if archive["cards"][:len(archive["rows"])] != deck[:len(archive["rows"])]:
        raise ValueError("Skipped a recorded release")
    bank = _read(prior.LIVE)["rows"][-1]["memory"]["after"]
    for row in archive["rows"]:
        if row["memory"]["before"] != bank:
            raise ValueError("Bank reset between points")
        bank = row["memory"]["after"]
    old = {tuple(tag) for _,_,tag in load_rows(prior.SOURCE)}
    surviving = sum(tuple(tag) in old for _,_,tag in load_rows(LIVE))
    count = cfg["already_acquired"] + additions(archive["rows"])
    if count < cfg["capacity"] and len(archive["rows"]) != len(deck):
        raise ValueError("Incomplete curriculum")
    if count >= cfg["capacity"] and surviving:
        raise ValueError("Original acquired fragments remain after a purported full FIFO turnover")
    if _hash(prior.weights(LIVE)) != archive["checkpoint_sha256"]:
        raise ValueError("Wrong final checkpoint")
    _write(ROOT/"boundary.json",dict(count=count, complete_turnover=count>=cfg["capacity"],
                                    remaining_original_rows=surviving, actual_points=len(archive["rows"]),
                                    final_tape=_hash(LIVE), final_bank=bank))


def exam(role):
    cfg=checked()
    if role=="after" and _read(ROOT/"boundary.json")["final_tape"] != _hash(LIVE):
        raise ValueError("No verified exit")
    sources = {"origin": prior.SOURCE, "before": prior.LIVE, "after": LIVE}
    prior.evaluate(role=role,plan=PLAN,path=ROOT/(role+".json.gz"),source=sources[role],
                   draw_count=len(cfg["assessment"]))


def report():
    cfg=checked()
    totals, rows = {}, {}
    for role,source in (("before",prior.LIVE),("after",LIVE)):
        d=_read(ROOT/(role+".json.gz"))
        bank=_read(source)["rows"][-1]["memory"]["after"]
        if (d["cards"]!=cfg["assessment"] or len(d["rows"])!=len(d["cards"]) or d["carry_sha256"]!=_hash(source)
                or any(r["memory"]["before"]!=bank or r["memory"]["after"]!=bank for r in d["rows"])):
            raise ValueError("Incomplete or mutable held checkpoint")
        rows[role]=d["rows"]
        totals[role]=prior.fresh.tally(d["rows"])
    paired=[dict(id=c["id"],before=u["score"]["learner"],after=v["score"]["learner"],shared=prior.same_offers(u,v))
            for c,u,v in zip(cfg["assessment"],rows["before"],rows["after"],strict=True)]
    delta=[p["after"]-p["before"] for p in paired]
    i=int(np.argmax(np.abs(delta)))
    _write(ROOT/"results.json", dict(boundary=_read(ROOT/"boundary.json"),totals=totals,pairs=paired,
           practice=prior.fresh.tally(_read(LIVE)["rows"]),paired=paired_delta(delta),
           largest_effect=dict(id=paired[i]["id"],diff=delta[i],other_pairs=paired_delta(delta[:i]+delta[i+1:]))))


def replication():
    cfg = checked()
    origin = _read(ROOT/"origin.json.gz")
    middle = _read(ROOT/"before.json.gz")
    expected = _read(prior.SOURCE)["rows"][-1]["memory"]["after"]
    if (origin["cards"] != cfg["assessment"] or len(origin["rows"]) != len(cfg["assessment"]) or
            origin["carry_sha256"] != _hash(prior.SOURCE) or
            any(r["memory"]["before"] != expected or r["memory"]["after"] != expected for r in origin["rows"])):
        raise ValueError("Full frozen original-bank panel required")
    matched = [dict(id=c["id"], origin=u["score"]["learner"], middle=v["score"]["learner"], shared=prior.same_offers(u,v))
               for c,u,v in zip(cfg["assessment"], origin["rows"], middle["rows"], strict=True)]
    diff = [m["middle"]-m["origin"] for m in matched]
    _write(ROOT/"origin-comparison.json",dict(origin=prior.fresh.tally(origin["rows"]), middle=prior.fresh.tally(middle["rows"]),
           pairs=matched, paired=paired_delta(diff), timing="Additional intact origin-bank comparison commissioned after "
           "the middle and late panel had been seen. Fixed full roster and raw streams; no exclusion or new training."))


def verify():
    result = _read(ROOT/"results.json")
    cases = [(g["id"], offer) for g in result["pairs"] for offer in g["shared"]
             if offer["near_paid"][0] != offer["near_paid"][1]]
    proofs = []
    for ident, offer in cases:
        both = {}
        for index, role in enumerate(("before","after")):
            doc = _read(ROOT/f"{role}.json.gz")
            row = next(r for r in doc["rows"] if r["shot"]["id"] == ident)
            receipt = prior.fresh.replay_record(role, doc, row)
            if receipt["clearance"]["penetration_samples"]:
                raise ValueError("CAD penetration on changed shared shot")
            actual = row["placements"]["delivered"][offer[f"{role}_leg"]]
            contact = actual["near_contact"]
            separation = next((e for e in row["events"] if contact and e["time"]>=contact["time"]
                               and e.get("collider")=="learner_racket" and e["kind"]=="separation"), None)
            both[role] = dict(replay=receipt, touched=bool(contact), paid=offer["near_paid"][index],
                              contact_time=contact["time"] if contact else None,
                              outgoing=separation["velocity"] if separation else None)
        proofs.append(dict(id=ident, incoming=offer["incoming_sha256"], outcomes=both))
    _write(ROOT/"native-changes.json", dict(result_sha256=_hash(ROOT/"results.json"), changes=proofs))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","train","origin","before","after","report","verify","replication"))
    stage=p.parse_args().stage
    if stage in ("origin","before","after"):
        exam(stage)
    else:
        {"seal":seal,"train":train,"report":report,"verify":verify,"replication":replication}[stage]()
