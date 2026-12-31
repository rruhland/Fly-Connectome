"""CL2036. Post-hoc comparisons of the same archived histories only."""
from collections import Counter
import json
from time import process_time
import numpy as np

from .lateral_confirm36 import N,ROOT,ANGLES,BODIES,archive


def failure(row):
    if not row["active"]:
        return "waiting"
    i = row["combined"]+1
    if i>=len(row["clearance"]):
        return "later_or_missing"
    hit = row["hits"][i]
    if hit[0]<=.05:
        return "slow"
    if hit[1]<.045:
        return "low"
    # A rise may occur after the controller has expired.
    if row["power"]<i:
        return "truncated"
    return "gap"


def describe(pairs):
    a,b = (np.array([x[k] for x in pairs]) for k in range(2))
    if not len(a):
        return dict(n=0)
    return dict(n=len(a),means=[a.mean(),b.mean()],medians=[np.median(a),np.median(b)],
                lower=(a<b).sum(),higher=(a>b).sum())


def diagnose(rows):
    before,after = (rows[k][N:] for k in ("stock","drift"))
    side,same,classes = [],[],[Counter(),Counter()]
    arms = [0,0]
    moves = []
    together = 0
    for a,b in zip(before,after,strict=True):
        if a["audit_signal"] is not None and b["audit_signal"] is not None:
            side.append([abs(r["audit_signal"][2])*1000. for r in (a,b)])
        if min(a["combined"],b["combined"])>=2:
            together += 1
            ok = [len(r["clearance"])>=4 for r in (a,b)]
            for i,hit in enumerate(ok):
                arms[i] += int(hit)
            if all(ok):
                same.append([r["hits"][3][2]*1000. for r in (a,b)])
        if (a["combined"]>=3)!=(b["combined"]>=3):
            won = b["combined"]>=3
            missed = a if won else b
            issue = failure(missed)
            classes[int(not won)][issue] += 1
            moves.append(dict(room=b["i"],offer=b["j"]+1,change=int(won)*2-1,issue=issue))
    return dict(speed_mm_s=describe(side),both_pairs=together,fourth=arms,radius_mm=describe(same),
                gain=classes[0],loss=classes[1],changes=moves)


def main():
    start = process_time()
    details = {}
    for angle in ANGLES:
        details[angle] = {}
        for body in BODIES:
            data = archive.load(ROOT/f"{angle}-{body}.json.gz")
            details[angle][body] = diagnose(data["histories"])
    with (ROOT/"diagnosis.json").open("x") as out:
        json.dump(dict(panels=details,cpu=process_time()-start,order=["stock","drift"]),out,
                  indent=2,default=lambda x:x.tolist(),allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    main()
