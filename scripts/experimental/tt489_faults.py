"""Locate the remaining physical failures after the two direct-arm comparisons."""
from collections import Counter
from pathlib import Path

from . import tt489_direct_streaks as study
from .tt4_transfer_trial import _read, _write


def audit():
    plan=study.seal()
    cohorts={}
    for name in ("sixteen_points","twenty_four_streaks"):
        summary={}
        for role in study.ROLES:
            if name=="sixteen_points":
                p=study.student.seal()
                points=[_read(study.student.ROOT/f"held-{c['id']}-{role}.json.gz") for c in p["held"]]
            else:
                streams=[_read(study.ROOT/f"streak-{i:02d}-{role}.json.gz") for i in range(len(plan["assessment"]))]
                if not all(r["complete"] for r in streams):
                    raise ValueError("Unfinished full streak in census")
                points=[p for r in streams for p in r["points"]]
            counts=Counter()
            faults=[]
            for point in points:
                s=study.native.native_stats(point["events"])
                awarded=study.native.update_count(0,s)
                counts.update(legal=s["near"],answered=s["answered"],ordinary_points=1)
                counts[awarded["reason"]]+=1
                if awarded["reason"]!="arm_fault":continue
                leg=point["placements"]["delivered"][-1]
                if leg["near_landed"]:raise ValueError("Failed terminal arm receipt already landed")
                touched=leg["near_contact"] is not None
                counts["arm_touched" if touched else "arm_untouched"]+=1
                faults.append(dict(id=point["card"]["id"],leg=leg["leg"],touched=touched,
                                   reason=s["reason"],receive=leg["receive_line"],lane=leg["observed_lane"]))
            summary[role]=dict(counts=dict(counts),faults=faults,
                               touched_reasons=dict(Counter(r["reason"] for r in faults if r["touched"])))
        cohorts[name]=summary
    _write(study.ROOT/"faults.json",cohorts)


if __name__=="__main__":audit()
