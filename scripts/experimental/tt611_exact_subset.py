"""Preserve raw mismatched bounce and omit its entire matched set from the fit."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import tt611_component_credit as study
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

A = study.A
S = A.S
SKIP = 20
ROOT = study.ROOT
RECORD = ROOT/"unmatched-20.json.gz"


def complete():
    p = study.check()
    S.C.worker([2])
    model = study.memory()
    for i in range(SKIP,len(p["practice"]),3):
        c = p["practice"][i]
        dest = RECORD if i==SKIP else study.path(i)
        if dest.exists():
            assert _read(dest)["protocol"]==_hash(study.PLAN)
            continue
        before = study.prior.baseline(c)
        start = process_time()
        trials = {}
        with patch.object(S.M.C.core,"draw",A.DRAW),S.C.NEAR.local.partner.enabled([]):
            snap = A.snapshot(c)
            assert snap["cut"]==before["cut"]
            for m in study.MASKS:
                if m in ("0000","1111") and i!=SKIP:
                    old = before if m=="0000" else _read(study.prior.ROOT/f'{c["id"]}-blend.json.gz')
                    assert old["cut"]==snap["cut"] and old["target"]["incoming"]==c["arrival"]
                    trials[m] = dict(legal=int(old["target"]["legal"]),archive=digest_json(old["actual_suffix"]))
                    continue
                try:
                    y = study.screen.short_grade(c,snap,study.Stroke(model,m))
                except AssertionError:
                    if (i,c["id"],m)!=(20,6448,"1010"):
                        raise
                    a = S.M.WORLD[0][0]
                    d = a.point_placements()["delivered"][c["leg"]]
                    arrived = A.receipts.arrival(a.events,d)
                    assert arrived!=c["arrival"]
                    other = before["placements"]["delivered"][c["leg"]]
                    assert digest_json(other["far_contact"])==digest_json(d["far_contact"])
                    y = dict(legal=None,observed=arrived,expected=c["arrival"],
                             actual_bounce=d["near_bounce"],archived_bounce=other["near_bounce"])
                else:
                    assert y["legal"] is not None
                trials[m] = y
        _write(dest,dict(protocol=_hash(study.PLAN),id=c["id"],trials=trials,cpu=process_time()-start))
        print(i,c["id"],[v["legal"] for v in trials.values()],flush=True)


def fit():
    p = study.check()
    normal,shuffled = study.Credit(),study.Credit()
    rows = []
    for i,c in enumerate(p["practice"]):
        z = _read(RECORD if i==SKIP else study.path(i))
        assert z["protocol"]==_hash(study.PLAN) and z["id"]==c["id"]
        y = [z["trials"][m]["legal"] for m in study.MASKS]
        if i==SKIP:
            assert y.count(None)==1
            rows.append(dict(id=c["id"],rewards=y,skipped=True,cpu=z["cpu"]))
            continue
        a,b = normal.choice(),shuffled.choice()
        normal.update(y)
        shuffled.update([y[j] for j in p["shuffles"][i]])
        rows.append(dict(id=c["id"],rewards=y,before=a,shuffled_before=b,legal=y[study.MASKS.index(a)],
                         shuffled_legal=y[study.MASKS.index(b)],after=normal.state(),shuffled_after=shuffled.state(),cpu=z["cpu"]))
    m = study.MASKS.index(normal.choice())
    summary = dict(policy=normal.state(),shuffled=shuffled.state(),advance=bool(
                   normal.gains[m]-normal.losses[m]>=3 and normal.losses[m]<=2),
                   pre_update=sum(r.get("legal",0) for r in rows),shuffled_pre_update=sum(r.get("shuffled_legal",0) for r in rows),
                   n=len(rows)-1,cpu=sum(r["cpu"] for r in rows))
    _write(study.FIT,dict(protocol=_hash(study.PLAN),subset=_hash(Path(__file__)),rows=rows,**summary))
    print(summary)


if __name__=="__main__":
    complete()
    fit()
