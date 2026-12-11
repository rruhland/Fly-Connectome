"""Check independent teacher search coverage and alignment with prior signed actions."""
from pathlib import Path
from statistics import median

from . import tt628_coordinated_sets as T
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def entries(p):
    for i,g in enumerate(p["groups"]):
        f = T.ROOT/f"set-{i:02}.json.gz"
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["i"]==i
        assert [r["case"] for r in z["rows"]]==g
        earlier = _read(T.D.ROOT/f"course-{i:02}.json.gz")
        for row,reference in zip(z["rows"],earlier["rows"],strict=True):
            c = row["case"]
            src = T.A.grade_record(c["origin"],c["point"])
            assert row["t"]==reference["t"]-T.D.DELAY+T.OFFSET
            assert row["prefix"]==digest_json(src["actions"][:row["t"]])
            assert row["u"]==src["actions"][row["t"]]
            assert len(row["choices"])==len({digest_json(y["path"]) for y in row["choices"]})
            assert all(len(y["path"])==T.N for y in row["choices"])
            assert len(row["notes"])<=1
            if row["notes"]:
                assert len(row["choices"])<=row["notes"][0]["legal_trials"]
            else:
                assert not row["choices"] and row["candidates"]==0
        yield f,z


def stats(rows):
    n = [len(r["choices"]) for r in rows]
    return dict(n=len(n),median=median(n),any=sum(v>0 for v in n),several=sum(v>=2 for v in n),
                options=sum(n),none=[r["case"]["id"] for r in rows if not r["choices"]])


def report():
    p = T.check()
    groups = list(entries(p))
    rows = [r for f,z in groups for r in z["rows"]]
    paid = stats([r for r in rows if r["case"]["paid"]])
    faults = stats([r for r in rows if not r["case"]["paid"]])
    advance = faults["any"]>=15 and faults["several"]>=10
    out = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),paid=paid,fault=faults,
               cpu=sum(z["cpu"] for _,z in groups),candidates=sum(r["candidates"] for r in rows),
               advance=advance)
    print(out)
    _write(T.ROOT/"summary.json",dict(out,files=[_hash(f) for f,z in groups]))


if __name__=="__main__":
    report()
