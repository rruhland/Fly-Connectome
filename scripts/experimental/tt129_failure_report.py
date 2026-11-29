"""Separate new simulated proposals, changed physical action, and paid learning."""

import argparse
from collections import Counter

import numpy as np

from . import tt129_failed_context as tt
from .tt4_transfer_trial import _hash,_write
from .tt48_contact_patch_report import replay


def changes(a,b):
    return next((j for j,(x,y) in enumerate(zip(a["actions"],b["actions"])) if x!=y),
                None if len(a["actions"])==len(b["actions"]) else min(len(a["actions"]),len(b["actions"])))


def first_end(r):
    n=r["score"]["learner"]
    if n:
        own=[e["step"] for e in r["events"] if e["kind"]=="legal_return" and e["side"]==1]
        return own[-n]
    return len(r["actions"])


def brief(r,reference):
    x=r["exploration"] or {}
    old=(reference["exploration"] or {}).get("search",{}).get("levels",[])
    now=x.get("search",{}).get("levels",[])
    diag=x.get("search",{}).get("final",{})
    diff=changes(r,reference)
    return dict(score=r["score"]["learner"],first_pay=r["first_pay"],same_incoming=tt.incoming(r,reference),
                changed_actions=diff,pre_return_change=diff is not None and diff<min(first_end(r),first_end(reference)),
                has_window=bool(x),ordinal=x.get("ordinal"),neighbors=x.get("neighbors"),
                proposed=sum(z["candidates"] for z in now),nominal_legal=sum(z["legal"] for z in now),
                confirmation=diag,issued=x.get("issued"),motor_paid=r["planner"].get("credited_fragments",0),
                touched=bool(r["placements"]["delivered"] and r["placements"]["delivered"][0].get("near_contact")),
                changed_proposals=bool(now and old and [z["goals_sha256"] for z in now]!=[z["goals_sha256"] for z in old]),
                unchanged_paid_bank=r["memory"]["before"]==r["memory"]["after"],cpu_s=r["runtime_cpu_s"])


def summary(verify=False):
    p=tt.preflight(); repeats=tt.stored(tt.REPEAT)
    practice=tt.stored(tt.PRACTICE); retention=tt.stored(tt.RETEST)
    doc=dict(protocol=_hash(tt.PLAN),complete=dict(repeats=repeats["complete"],practice=practice["complete"],retention=retention["complete"]))
    a=[]
    for r in repeats["rows"]:
        a.append(dict(id=r["id"],paired=r.get("paired",{}), arms={m:[brief(z,tx[0]) for z in tx] for m,tx in r["arms"].items() if tx}))
    doc["repeats"]=a
    doc["practice"]=[]
    winner=None
    central={r["id"]:r["arms"]["fixed"][0] for r in repeats["rows"] if r["arms"].get("fixed")}
    for s in practice["rows"]:
        item=dict(id=s["id"],round=s["round"],arms={m:brief(r,central[s["id"]]) for m,r in s["arms"].items()})
        if winner is None and any(v["first_pay"] and v["same_incoming"] and v["issued"] and not central[s["id"]]["first_pay"]
                                  for v in item["arms"].values()):
            m=next(k for k,v in item["arms"].items() if v["first_pay"] and v["same_incoming"] and v["issued"])
            winner=(s["case"], s["round"], m, s["arms"][m])
        doc["practice"].append(item)
    doc["retention"]=[]
    for s in retention["rows"]:
        if "frozen" not in s["arms"]:continue
        original=central[s["id"]]
        changed=s["arms"]["frozen"]
        left=original["placements"]["delivered"][0].get("receive_line")
        right=(changed["placements"]["delivered"] or [{}])[0].get("receive_line")
        delta=None if left is None or right is None else (np.array(right["xyz"])-left["xyz"]).tolist()
        doc["retention"].append(dict(id=s["id"],kind=s["kind"],matched_first=s.get("matched_first"),
            not_original_incoming=not tt.incoming(original,changed),delta_receive_xyz_m=delta,
            arms={m:brief(r,changed) for m,r in s["arms"].items()}))
    doc["counts"]={}
    for part in ("practice","retention"):
        c={}
        for r in doc[part]:
            for mode,d in r["arms"].items():
                t=c.setdefault(mode,Counter())
                flag=(r.get("kind",part),)
                for key in flag:
                    t[f"{key}_first"]+=d["first_pay"]
                t.update(points=1,first=d["first_pay"],total=d["score"],windows=d["has_window"],
                         different_proposals=d["changed_proposals"],issued=bool(d["issued"]),
                         different_actual_first_commands=d["pre_return_change"],
                         nominal_legal=d["nominal_legal"],native_proposals=d["proposed"])
        doc["counts"][part]={k:dict(v) for k,v in c.items()}
    if winner is not None and verify:
        i,j,m,tape=winner
        base=p["roster"][i]
        case=dict(base["card"],reply_seed=base["future_seeds"][j+2])
        with tt.school.enabled(cameras=False):
            doc["witness"]=dict(id=case["id"],arm=m,replay=replay(base["ready"],case,tape))
    _write(tt.ROOT/"report.json",doc)
    print(doc["complete"],doc["counts"],flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--verify",action="store_true")
    summary(q.parse_args().verify)
