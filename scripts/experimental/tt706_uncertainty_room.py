"""Bound the value of a more expensive uncertainty readout on matched native competitions."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
import sys

from . import tt653_body_feedback as B, tt644_effect_learning as E
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path("artifacts/tt706_uncertainty_room")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    ids = _read(B.INDEX)["rows"]
    assert len(ids)==64
    files = [Path(__file__),Path(E.__file__),Path(E.T.fast.__file__),Path(E.E.__file__),B.INDEX,
             E.T.PLAN,E.E.PLAN,*[B.source(i,j) for i in range(64) for j in range(13)],
             *[E.T.path(g) for g in _read(E.T.PLAN)["games"] if g["role"]=="practice"]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="TT573 has 13 signed interventions on each of 64 arrivals but only ten prior "
        "encoder samples before cue +10. Check that ten instead of 24 prior samples reproduce "
        "at least 95 percent of the TT643 practice nominal grades by binary label. Use exactly "
        "the signed suffix of every intervention starting at +10. For each physically legal "
        "and failed pair from one arrival compare the TT641 nominal cost. Average first per "
        "arrival, then by parent. Measure room for improvement overall and within the same "
        "nominal legality and <=1 cost difference. No decisions use the actual future suffix.",
        gate="If the ordinary model already ranks more than 92 percent correctly, no predictor "
        "can improve by 8 percentage points. Unless at least 20 parents in either comparison "
        "admit that much aggregate room, stop before nuisance evaluation. If enough room, grade "
        "the same actions under the two TT38 conditions, require >=8 points improvement by "
        "worst-case cost overall or on the matched pairs with >=20 parents, gains in both "
        "exposures. Training information test only."))


def compare(paid,labels,cost):
    good,bad = np.where(paid[:,None]&~paid[None,:])
    diff = cost[bad]-cost[good]
    matched = (labels[good]==labels[bad])&(np.abs(diff)<=1.)
    def result(d):
        return dict(pairs=len(d),concordance=float((.5+.5*np.sign(d)).mean()) if len(d) else None)
    return dict(all=result(diff),matched=result(diff[matched]))


def aggregate(rows,key):
    grouped = {}
    for r in rows:
        if r[key]["pairs"]:
            grouped.setdefault(r["parent"],[]).append(r[key]["concordance"])
    mean = float(np.mean([np.mean(d) for d in grouped.values()])) if grouped else None
    return dict(parents=len(grouped),pairs=sum(r[key]["pairs"] for r in rows),
                mean=mean,room=bool(len(grouped)>=20 and mean<=.92))


def trial(g,h,actions,limits):
    assert len(h)==11 and h[-1]["x"][4]<-.85
    ref = E.T.fast.load_state(g,h,10)
    path = E.T.fast.nominal.goals(ref,np.asarray(actions),*limits)
    loss,ok,*_ = g.trial([path],long=True)
    assert np.isfinite(loss[0])
    return float(loss[0]),bool(ok[0])


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)["pins"].items())
    ids = _read(B.INDEX)["rows"]
    limits = E.limits()
    cases = list(E.records("practice"))
    with E.E.grade_environment() as g,patch.object(E.T.fast,"WARMUP",10):
        start = process_time()
        parity = sum(trial(g,v["history"][14:25],v["actions"],limits)[1]==v["grade"]["ok"][0] for v in cases)
        assert len(cases)==148 and parity>=.95*len(cases),parity
        warm = process_time()-start
        rows = []
        for i,c in enumerate(ids):
            src = [_read(B.source(i,j)) for j in range(13)]
            assert all(v["case"]==c["id"] and v["intent_index"]==j and v["cut"]==src[0]["cut"]
                       for j,v in enumerate(src))
            paid = np.array([v["target"]["legal"] for v in src])
            cost,labels = zip(*[trial(g,v["public_suffix"][:11],v["actual_suffix"][10:31],limits) for v in src])
            rows.append(dict(i=i,parent=c["parent"],width=c["width"],paid=paid.tolist(),cost=cost,labels=labels,
                             **compare(paid,np.array(labels),np.array(cost))))
        cpu = process_time()-start
    stats = {key:aggregate(rows,key) for key in ("all","matched")}
    result = dict(stats=stats,parity=parity,warm=warm,cpu=cpu,advance=any(v["room"] for v in stats.values()))
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),rows=rows))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()
