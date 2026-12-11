"""Compare nominal labels to actual native outcomes under the same approaches."""
from itertools import combinations
from pathlib import Path
from statistics import mean

from . import tt623_label_fidelity as T, tt623_nominal as runner
from .tt4_transfer_trial import _read, _hash, _write


def classification(rows):
    tp = sum(a and b for a,b in rows)
    tn = sum(not a and not b for a,b in rows)
    p = sum(a for a,b in rows)
    n = len(rows)-p
    return dict(n=len(rows),paid=p,fault=n,paid_correct=tp,fault_correct=tn,balanced=.5*(tp/p+tn/n))


def score(outcomes,pred,prefix):
    ratings = []
    for a,b in combinations(outcomes,2):
        if outcomes[a]==outcomes[b]:
            continue
        x,y = (a,b) if outcomes[a] else (b,a)
        delta = pred[prefix+y]["loss"]-pred[prefix+x]["loss"]
        ratings.append(1. if delta>0 else 0. if delta<0 else .5)
    return mean(ratings) if ratings else None


def report():
    p = T.check()
    demo,actual,parents,changed,rows = [],[],[],[],[]
    for i,c in enumerate(p["cases"]):
        f = T.ROOT/f"trial-{i:02}.json"
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["i"]==i
        y,zp = z["labels"],z["pred"]
        assert len(y)==(5 if c["pilot"] else 2)
        choices = {k:v for k,v in y.items() if k!="original"}
        for k,v in y.items():
            actual.append((v,zp[k]["legal"]))
            if k!="original":
                demo.append((v,zp["demo-"+k]["legal"]))
        parent = score(choices,zp,"demo-")
        if c["pilot"] and parent is not None:
            parents.append(parent)
        flip = score({k:y[k] for k in ("original","mean")},zp,"")
        if flip is not None:
            changed.append(flip)
        rows.append(dict(i=i,id=c["id"],sha256=_hash(f),cpu=z["cpu"],batch=z["batch_s"],
                         concordance=parent,flip=flip))
    assert len(changed)==14
    labels = classification(demo)
    order = mean(parents) if parents else None
    passed = labels["balanced"]>=.75 and len(parents)>=5 and order>=.70
    result = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),runner=_hash(Path(runner.__file__)),
                  demo=labels,actual=classification(actual),parents=len(parents),order=order,
                  correct_flips=sum(changed),flips=len(changed),passes=passed,suffix_passes=sum(changed)>=11,
                  cpu=sum(r["cpu"] for r in rows),batch=sum(r["batch"] for r in rows))
    print(result)
    _write(T.ROOT/"summary.json",dict(result,rows=rows))


if __name__=="__main__":
    report()
