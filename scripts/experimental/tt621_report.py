"""Audit the second, separate later-ball comparison with actual continuation."""
from pathlib import Path

from . import tt621_later_recall as T, tt612_report as signed
from .tt4_transfer_trial import _read, _write, _hash


def report():
    p = T.check()
    rows = []
    for c in p["cases"]:
        f = T.ROOT/f'{c["id"]}-mean.json.gz'
        z = _read(f)
        original = T.old.baseline(c)
        assert z["protocol"]==_hash(T.PLAN) and z["scorable"]
        assert z["source"]==original["target"]
        assert z["cut"]==original["cut"] and z["actual_suffix"][:10]==original["actual_suffix"][:10]
        assert z["target"]==T.A.receipts.pair_result(z,c["leg"]) and z["target"]["incoming"]==c["arrival"]
        rows.append(dict(id=c["id"],leg=c["leg"],source=z["source"],mean=z["target"],
                         entries=z["ids"],cpu=z["cpu"],sha256=_hash(f)))
    stats = {role:dict(legal=sum(v[role]["legal"] for v in rows),
                       answered=sum(v[role]["powered"] for v in rows),
                       next_legal=sum(v[role]["next_legal"] is True for v in rows),
                       offered=sum(v[role]["next_legal"] is not None for v in rows))
             for role in ("source","mean")}
    d = stats["mean"]
    d["saved"] = [r["id"] for r in rows if r["mean"]["legal"] and not r["source"]["legal"]]
    d["lost"] = [r["id"] for r in rows if not r["mean"]["legal"] and r["source"]["legal"]]
    passed = len(d["saved"])>=3 and len(d["lost"])<=1 and d["next_legal"]>=stats["source"]["next_legal"]
    result = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=rows,stats=stats,passed=passed,
                  cpu=sum(x["cpu"] for x in rows))
    print(stats,passed,result["cpu"],flush=True)
    _write(T.ROOT/"summary.json",result)
    return stats


if __name__=="__main__":
    signed.signed_changed(T,report(),("mean",))
