"""Does one actually paid portfolio probe influence the next optical choice?"""

import argparse

import numpy as np

from . import tt135_paid_exploration as test
from .tt111_course_report import validate as referee
from .tt19_view_full_game import digest_json
from .tt41_shallow_grip import GripClearance
from .tt69_clamp_school import verify

ROOT, mpc = test.ROOT, test.mpc
PLAN, VERIFY, OUT = (ROOT / n for n in ("retain.protocol.json","3431-cad.json","retained.json.gz"))
RETAIN = ("stock", "reward", "swap")


def evidence():
    p = test.preflight(); d = test._read(test.OUT)
    if not d["complete"]:
        raise ValueError("Do not interrupt the primary protocol")
    j, case = next((j,r) for j,r in enumerate(d["trials"]) if r["id"]==3431 and r["round"]==0)
    a,b = (case["arms"][k] for k in ("schedule","feedback")); prior_bank = d["trials"][j-1]["arms"]["schedule"]
    if not (a["score"]["learner"]==5 and b["score"]["learner"]==0 and case["matched"]["schedule"]["same_incoming"]
            and case["matched"]["feedback"]["same_incoming"] and a["memory"]["before"]==b["memory"]["before"]
            ==prior_bank["memory"]["after"] and a["decision"]["choice"]!=b["decision"]["choice"]
            and a["decision"]["paid"] is True and b["decision"]["paid"] is False):
        raise ValueError("The source is not the same awarded/missed matched pair")
    keys = {k: z["decision"] for k,z in (("paid",a),("missed",b))}
    true = [keys[k].copy() for k in ("paid","missed")]
    swap = [r | {"paid":not r["paid"]} for r in true]
    initial = [o for z in d["initial"] for o in test.decision(z["native"])]
    return p,case,prior_bank,initial,{"stock":[],"reward":true,"swap":swap}


def seal():
    p,case,bank,initial,memory = evidence()
    c = case["card"]
    rng = np.random.default_rng(135343120)
    exact = dict(c,reply_seed=int(rng.integers(1,2**30)))
    i = p["items"][case["index"]]
    used = {r["reply_seed"] for r in (*i["repeat"],*i["redraw"])}
    if exact["reply_seed"] in used:
        raise ValueError("Need an unused subsequent reply stream")
    independent = [c for i in p["items"] if i["id"] in {3431,10762} for c in i["redraw"]]
    doc = dict(source=test._hash(test.OUT),initial_bank=bank["checkpoint"],initial_bank_sha256=bank["checkpoint_sha256"],
        taught_release=3431, exact=exact, independent=independent, association=memory,
        rule="One actually paid and one missed source probe, already executed on the identical physical 3431 offer."
             " Freeze the same pre-probe ordinary base memory for all arms. Feed both identical ordinary public cue-option"
             " records to the reward learner and swapped control, with only the two outcome flags swapped. All arms replay"
             " one exact first draw with a new random subsequent stream. Test changed first draws only if rewarded recall"
             " reproduces the scored first shot and the swapped control does not. Four first draws were already assigned"
             " before the discovery trials, two each on 3431 and 10762. These physical launches use the same broad law."
             " Keep genuine within-point paid learning but do not update the frozen selector or carry other effects across these evaluation points.")
    if PLAN.exists() and test._read(PLAN)!=doc:
        raise ValueError("Do not change a paired lesson")
    test._write(PLAN,doc)
    return doc


def audit():
    p,case,bank,initial,memory = evidence()
    ready = np.asarray(test._read(mpc.BANK.with_suffix(".json"))["ready"])
    result = dict(practice=test._hash(test.OUT), first_incoming_identical=True,
                  initial_bank=bank["checkpoint"],initial_bank_sha256=bank["checkpoint_sha256"],rows={})
    with test.tt.school.enabled(),mpc.centered(ready):
        a = mpc.arena(width=64,height=48,detail="cad")
        guard = GripClearance(a.model,stock=True)
        try:
            for name,r in case["arms"].items():
                s = referee(case["card"],r)
                clr = verify(a,case["card"],r["shot"],dict(r,controls=r["actions"]),guard)
                if clr["penetration_samples"]:
                    raise ValueError("Independent real tape has CAD penetration")
                check = dict(learner=s["learner"],opponent=s["opponent"],ready_commands=len(r["actions"]),
                    exact_events=digest_json(r["events"]),commands=digest_json(r["actions"]),
                    actual_paid_reply_flags=[z["near_landed"] for z in r["placements"]["delivered"]],
                    legal_cap=s["learner"]==5,clearance=clr)
                result["rows"][name] = check
                print("CAD 3431",name,s["learner"],clr["samples"],flush=True)
        finally:
            a.close()
    test._write(VERIFY,result)


def exact_lesson(arms, known):
    a,b,h = (arms[k] for k in RETAIN)
    match_lesson = [test.prior.incoming(known,v) for v in (a,b,h)]
    first = b["placements"]["delivered"][:1]
    w = known["placements"]["delivered"][0]
    exact_return = bool(first and digest_json(first[0]["near_contact"])==digest_json(w["near_contact"])
                        and first[0]["near_landed"])
    pay = next(v for v in known["events"] if v["kind"]=="legal_return" and v["side"]==1
               and v["time"]>w["near_contact"]["time"])
    exact_prefix = (digest_json([v for v in known["events"] if v["time"]<=pay["time"]])==
                    digest_json([v for v in b["events"] if v["time"]<=pay["time"]]))
    selective = bool(all(match_lesson) and exact_prefix and exact_return and
                     all(v["decision"] and v["decision"]["issued"] for v in (b,h)) and
                     not a["score"]["learner"] and not h["score"]["learner"])
    return dict(lesson_incoming=match_lesson,exact_lesson_return=exact_return,exact_lesson_event_prefix=exact_prefix,
                selective_exact_recall=selective)


def run():
    protocol = seal(); p,case,bank,initial,memory = evidence()
    if not VERIFY.exists() or test._read(VERIFY)["practice"]!=test._hash(test.OUT):
        raise ValueError("Verify the actual paid source first")
    h = test._hash(PLAN)
    d = test._read(OUT) if OUT.exists() else dict(protocol=h,rows=[],complete=False)
    if d["protocol"]!=h:
        raise ValueError("Prior played changed protocol")
    known = case["arms"]["schedule"]
    # Previously in-memory event tuples were compared to JSON lists. Use
    # canonical serialization for the same exact-match gate, including the
    # preserved first run. Never reissue any already executed game.
    if d["rows"]:
        first = d["rows"][0]; recomputed = exact_lesson(first["arms"],known)
        if any(first.get(k)!=v for k,v in recomputed.items()):
            first.update(recomputed)
            d["canonical_exact_gate_rechecked"] = True
            d["complete"] = False
            d.pop("stop",None)
            test._write(OUT,d)
    if d["complete"]:
        return
    deck = [protocol["exact"],*protocol["independent"]]
    grouped = {item["id"]:item for item in p["items"]}
    ready = test._read(mpc.BANK.with_suffix(".json"))["ready"]
    with test.tt.school.enabled(),mpc.centered(ready):
        lab = test.Session(p)
        try:
            for j,c in enumerate(deck[len(d["rows"]):],len(d["rows"])):
                if j>0 and not d["rows"][0]["selective_exact_recall"]:
                    d["stop"] = "Reward association did not selectively recall the exact first success"
                    break
                arms = {k:lab.play(grouped[c["id"]],c,k if k=="stock" else "feedback",initial,memory[k],bank,frozen=True)
                          for k in RETAIN}
                a,b,h = (arms[k] for k in RETAIN)
                matches = [test.prior.incoming(a,v) for v in (b,h)]
                exact = exact_lesson(arms,known) if j==0 else {}
                d["rows"].append(dict(index=j,card=c,arms=arms,paired_incoming=matches,**exact))
                test._write(OUT,d)
            d["complete"]=True; test._write(OUT,d)
        finally:
            lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","audit","run"))
    globals()[p.parse_args().stage]()
