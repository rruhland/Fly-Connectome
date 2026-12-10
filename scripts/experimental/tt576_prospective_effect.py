"""Predict each candidate's optical effect before the ball is struck, then grade actual physical outcomes."""
from pathlib import Path

import numpy as np

from . import tt571_actuated_course as course
from .tt4_transfer_trial import _read, _write

ROOT=Path("artifacts/tt576_observed_effect")


def first_effect(branch):
    # The public award or end of this point closes the current stroke's readout.
    start=branch["cut"]["t"]
    ends=[e["time"] for e in branch["events"] if e["time"]>=start/60 and
          (e["kind"]=="point" or (e["kind"]=="legal_return" and e["side"]==1))]
    if not ends:
        return None
    samples=[v for v in branch["public_suffix"] if start<=v["t"] and v["t"]/60<min(ends)]
    return course.observed_departure(samples)


def fit(rows,mode,reference):
    x=[];y=[]
    for r in rows:
        a=r["effects"][mode]
        b=r["effects"]["zero"] if reference else [0.,0.,0.]
        if a is not None and b is not None:
            x.append(r["feature"]);y.append(np.asarray(a)-b)
    x=np.asarray(x);y=np.asarray(y)
    penalty=np.eye(x.shape[1])*2.
    penalty[0,0]=.01
    return np.linalg.solve(x.T@x+penalty,x.T@y)


def main():
    optical=_read(ROOT/"held-camera.json")
    center=np.array(optical["center"])
    inverse=np.linalg.inv(optical["covariance"])
    def loss(v):
        d=v-center
        return float(d @ inverse @ d)
    rows=[]
    for case in course.check()["acquisition"]:
        branches={k:_read(course.fpath(case,k)) for k in course.MODES}
        if not all(b["scorable"] for b in branches.values()):
            continue
        rows.append(dict(id=case["id"],group=case["group"], feature=branches["zero"]["cut"]["feature"],
            effects={k:first_effect(b) for k,b in branches.items()},
            paid={k:b["target"]["legal"] for k,b in branches.items()},
            answered={k:b["target"]["powered"] for k,b in branches.items()}))
    output=[]
    for row in rows:
        train=[r for r in rows if r["id"]!=row["id"]]
        f=np.array(row["feature"])
        base=f@fit(train,"zero",False)
        predicted={"zero":base}
        for k in course.MODES[1:]:
            predicted[k]=base+f@fit(train,k,True)
        chosen=min(predicted,key=lambda k:loss(predicted[k]))
        observed={k:a for k,a in row["effects"].items() if a is not None}
        after=min(observed,key=lambda k:loss(np.asarray(observed[k]))) if observed else "zero"
        output.append(dict(**row, selected=chosen, observed_best=after,
            predicted_loss={k:loss(v) for k,v in predicted.items()}))
    stats={}
    for source in ("selected","observed_best"):
        stats[source]=dict(total=len(rows), paid=sum(r["paid"][r[source]] for r in output),
            rescued=sum(r["paid"][r[source]] and not r["paid"]["zero"] for r in output),
            harmed=sum(not r["paid"][r[source]] and r["paid"]["zero"] for r in output),
            actual_powered=sum(r["answered"][r[source]] for r in output))
    stats["zero"]=sum(r["paid"]["zero"] for r in output)
    _write(ROOT/"direct-choice.json",dict(method="Fit the stock optical departure and differential public departures for "
        "other issuable actions on other release IDs. Before acting, choose the predicted departure nearest to the "
        "earlier learned successful-motion reference. Every selected label is the actual incurred native award. "
        "Observed_best is an unavailable after-action diagnostic. This is retrospective matched practice, not full games.",
        rows=output,summary=stats))
    print(stats)


if __name__ == "__main__":
    main()
