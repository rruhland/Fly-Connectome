"""Audit arm contact and terminal failure mode from all assigned native games."""
from collections import Counter
from statistics import median
from . import tt464_opponent_reliability as reliability
from .tt4_transfer_trial import _write
from .tt_rally_credit import rally_outcomes


def report():
    rows=reliability.checked_rows("candidate",reliability.ROOT)
    by_stage={key:Counter() for key in ("opening","later")}
    reasons={key:Counter() for key in ("touched_fault","missed_contact")}
    points=[]
    for row in rows:
        point=row["point"]
        points.append(point["closing_count"])
        receipts=point["placements"]["delivered"]
        for index,(receipt,score) in enumerate(zip(receipts,rally_outcomes(point["events"]),strict=True)):
            if bool(receipt["near_landed"])!=score["legal"]:
                raise ValueError("Native landing and public referee disagree")
            if score["legal"]:
                label="legal"
            else:
                if index+1!=len(receipts) or point["reason"]!="arm_fault":
                    raise ValueError("Unresolved or nonterminal loss")
                label="touched_fault" if receipt["near_contact"] else "missed_contact"
                reasons[label][point["terminal"]["reason"]]+=1
            by_stage["later" if index else "opening"][label]+=1
    _write(reliability.ROOT/"arm-faults.json",dict(games=len(rows),legal=sum(points),
           median_per_point=median(points),max_per_point=max(points),
           no_feed=sum(r["no_feed"] for r in rows),stages=by_stage,reasons=reasons))


if __name__=="__main__":
    report()
