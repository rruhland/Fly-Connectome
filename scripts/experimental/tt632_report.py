"""Audit matched continuation and reissue all changes versus stock."""
from pathlib import Path
import numpy as np
from . import tt632_reobserve as T, tt612_report as signed
from .tt4_transfer_trial import _read, _write, _hash


def report():
    p = T.check()
    with np.load(T.J.MODEL) as u,np.load(T.MODEL) as v:
        models = {5:T.J.Prior(u["x"],u["y"]),10:T.J.Prior(v["x"],v["y"])}
    rows = []
    for c in p["cases"]:
        f = T.ROOT/f'{c["id"]}.json'
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN)
        row = dict(id=c["id"],stock=z["source"],cpu=z["cpu"],source=_hash(f))
        for role in T.ROLES:
            g = T.ROOT/f'{c["id"]}-{role}.json.gz'
            r = _read(g)
            assert z["roles"][role]["sha256"]==_hash(g)
            assert r["target"]==T.A.receipts.pair_result(r,c["leg"]) and r["target"]["incoming"]==c["arrival"]
            for reading in r["forecasts"]:
                j = reading["i"]
                obs = r["public_suffix"][j]
                k = T.J.key(obs["x"],obs["q"],obs["ref"],r["public_suffix"][j-1]["q"])
                np.testing.assert_array_equal(k,reading["key"])
                np.testing.assert_allclose(obs["q"][:5]+models[j].predict(k).reshape(-1,5),
                                           reading["targets"],atol=1e-12,rtol=0.)
            if role=="commit":
                commands = r["actual_suffix"][:10]
            else:
                assert r["actual_suffix"][:10]==commands
            row[role] = r["target"]
        rows.append(row)
    stats = {r:dict(legal=sum(v[r]["legal"] for v in rows),answered=sum(v[r]["powered"] for v in rows),
                saved=[v["id"] for v in rows if v[r]["legal"] and not v["stock"]["legal"]],
                lost=[v["id"] for v in rows if not v[r]["legal"] and v["stock"]["legal"]],
                next_legal=sum(v[r]["next_legal"] is True for v in rows),
                offered=sum(v[r]["next_legal"] is not None for v in rows))
             for r in ("stock",*T.ROLES)}
    a,b = stats["refresh"],stats["commit"]
    passed = (a["legal"]>=max(b["legal"]+2,21) and len(a["lost"])<=1
              and a["next_legal"]>=max(b["next_legal"],stats["stock"]["next_legal"]))
    cpu = sum(v["cpu"] for v in rows)
    print(stats,passed,cpu,flush=True)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=rows,
                                      stats=stats,passed=passed,cpu=cpu))
    return stats


if __name__=="__main__":
    signed.signed_changed(T,report(),T.ROLES)
