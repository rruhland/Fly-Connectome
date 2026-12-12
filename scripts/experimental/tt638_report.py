"""Reconcile native signed prefixes, leave-release-out takeovers and short-grader scores."""
from pathlib import Path

from . import tt638_ordinary_takeover as T
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def report():
    p = T.check()
    rows = []
    cpu = branch = 0.
    steps = 0
    files = []
    for g in p["games"]:
        f = T.ROOT/f'game-{g["index"]:02}.json.gz'
        z = _read(f)
        files.append(_hash(f))
        src = _read(Path(g["file"]))["record"]
        assert z["protocol"]==_hash(T.PLAN) and z["index"]==g["index"]
        assert z["prefix"]==digest_json(src["actions"][:z["steps"]])
        assert z["events"]==digest_json(src["events"][:z["n_events"]])
        awards = T.rally_outcomes(src["events"][:z["n_events"]])
        assert sum(a["legal"] for a in awards)==len(g["cases"])
        steps += z["steps"]
        cpu += z["cpu"]
        for row,c in zip(z["rows"],g["cases"],strict=True):
            t = c["t"]
            record = src["public_demonstration"][t]
            assert all(row["cut"][k]==record[k] for k in ("x","q","ref","t"))
            r = T.A.receipts.pair_result(src,c["leg"])
            assert r["legal"] and r["incoming"]==c["arrival"]
            a,b = (row["results"][k] for k in T.ROLES)
            assert a["commands"][0]==row["cut"]["u"]
            assert b["commands"][:10]==src["actions"][t:t+10]
            assert b["observed"][:11]==[v["x"] for v in src["public_demonstration"][t:t+11]]
            branch += a["cpu"]+b["cpu"]
            rows.append(dict(game=g["index"],leg=c["leg"],pupil=bool(a["legal"]),after10=bool(b["legal"]),
                             first=bool(c["leg"]==0),pupil_touch=a["touch"],after10_touch=b["touch"]))
    n = len(rows)
    counts = {}
    for k,x in (("all",rows),("open",[v for v in rows if v["first"]]),("later",[v for v in rows if not v["first"]])):
        counts[k] = dict(n=len(x),pupil=sum(v["pupil"] for v in x),after10=sum(v["after10"] for v in x),
                         saved=sum(v["after10"] and not v["pupil"] for v in x),
                         lost=sum(v["pupil"] and not v["after10"] for v in x))
    m = counts["all"]
    miss = n-m["pupil"]
    decision = "distribution" if miss<6 else "prep" if 2*m["saved"]>=miss and m["saved"]>m["lost"] else "later"
    unit = cpu/n
    previous = _read(T.T.ROOT/"summary.json")
    cheaper = unit<previous["cpu"]/len(previous["rows"])
    print(counts,decision,cheaper,cpu,branch,unit,steps,flush=True)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),files=files,rows=rows,
        counts=counts,cpu=cpu,branch_cpu=branch,unit=unit,steps=steps,cheaper=cheaper,decision=decision))


if __name__=="__main__":
    report()
