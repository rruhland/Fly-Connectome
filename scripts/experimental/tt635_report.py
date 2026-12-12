"""Check held transfer and verify all new outcomes by physical command replay."""
from pathlib import Path
import numpy as np

from . import tt635_earned_preparation as T, tt612_report as signed
from .tt4_transfer_trial import _read, _write, _hash


def report():
    p = T.check()
    with np.load(T.MODEL) as z:
        prior = T.J.Prior(z["x"],z["y"])
        data = dict(z)
    rows = []
    for c in p["cases"]:
        old = T.A.grade_record(c["origin"],c["point"])
        stock = T.A.receipts.pair_result(old,c["leg"])
        assert stock["legal"]==c["paid"] and stock["incoming"]==c["arrival"]
        row = dict(id=c["id"],stock=stock,cpu=0.,paths={},release=c["release"])
        for role in T.ROLES:
            f = T.ROOT/f'{c["id"]}-{role}.json.gz'
            r = _read(f)
            assert r["protocol"]==_hash(T.PLAN) and r["mode"]==role and r["scorable"]
            assert r["target"]==T.A.receipts.pair_result(r,c["leg"]) and r["target"]["incoming"]==c["arrival"]
            assert all(a["change"]==0 for a in r["public_suffix"][T.N:])
            s = r["cut"]
            k = T.J.key(s["x"],s["q"],s["ref"],s["prev"])
            y = prior.predict(k)+T.J.kernel(k[None],data["keys"])[0]@data[role]
            np.testing.assert_allclose(s["q"][:5]+y.reshape(T.N,5),r["forecast"],atol=1e-12,rtol=0.)
            if role=="paired":
                first = r
                row["cpu"] += r["prefix_s"]
            else:
                assert s==first["cut"]
                row[role+"_max_difference"] = float(np.max(abs(np.subtract(first["forecast"],r["forecast"]))))
            row[role] = r["target"]
            row["paths"][role] = _hash(f)
            row["cpu"] += r["cpu_s"]
        rows.append(row)
    stats = {r:dict(legal=sum(v[r]["legal"] for v in rows),answered=sum(v[r]["powered"] for v in rows),
                saved=[v["id"] for v in rows if v[r]["legal"] and not v["stock"]["legal"]],
                lost=[v["id"] for v in rows if not v[r]["legal"] and v["stock"]["legal"]],
                next_legal=sum(v[r]["next_legal"] is True for v in rows),
                offered=sum(v[r]["next_legal"] is not None for v in rows)) for r in ("stock",*T.ROLES)}
    good = [k for k in T.ROLES if len(stats[k]["saved"])>=4 and len(stats[k]["lost"])<=1
            and stats[k]["next_legal"]>=stats["stock"]["next_legal"]]
    paired = "paired" in good and stats["paired"]["legal"]>max(stats[r]["legal"] for r in ("base","imitate"))
    cpu = sum(r["cpu"] for r in rows)
    print(stats,good,paired,cpu,flush=True)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=rows,stats=stats,
                                      advance=good,paired=paired,cpu=cpu))
    return stats


if __name__=="__main__":
    signed.signed_changed(T,report(),T.ROLES)
