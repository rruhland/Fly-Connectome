"""Price the acceptable-change sets before fitting a policy or opening the held test."""
from pathlib import Path
from statistics import median
import numpy as np

from . import tt626_acceptable_changes as T
from .tt4_transfer_trial import _read, _hash, _write
from .tt19_view_full_game import digest_json


def records(p):
    for i,g in enumerate(p["groups"]):
        f = T.ROOT/f"course-{i:02}.json.gz"
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["i"]==i
        assert [r["case"] for r in z["rows"]]==g
        for row in z["rows"]:
            c = row["case"]
            src = T.A.grade_record(c["origin"],c["point"])
            assert row["prefix"]==digest_json(src["actions"][:row["t"]])
            assert row["u"]==src["actions"][row["t"]]
            assert len(row["legal"])==len(row["loss"])==97
            ok = np.array(row["legal"][1:],bool).reshape(3,-1)
            assert row["robust"]==(np.flatnonzero(ok.all(0))+1).tolist()
        yield f,z


def stats(rows):
    n = [len(r["robust"]) for r in rows]
    return dict(n=len(n),nominal_zero_paid=sum(r["legal"][0] for r in rows),median=median(n),
                any=sum(v>0 for v in n),three=sum(v>=3 for v in n),
                middle_any=sum(any(r["legal"][33:65]) for r in rows))


def report():
    p = T.check()
    groups = list(records(p))
    rows = [r for f,z in groups for r in z["rows"]]
    paid = stats([r for r in rows if r["case"]["paid"]])
    faults = stats([r for r in rows if not r["case"]["paid"]])
    advance = faults["any"]>=.6*faults["n"] and faults["three"]>=.4*faults["n"]
    out = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),paid=paid,fault=faults,
               cpu=sum(z["cpu"] for _,z in groups),batch=sum(r["batch"] for r in rows),
               trials=97*len(rows),advance=advance)
    print(out)
    _write(T.ROOT/"summary.json",dict(out,files=[_hash(f) for f,z in groups]))


if __name__=="__main__":
    report()
