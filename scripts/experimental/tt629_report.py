"""Every changed target, lower-level reference fit and next paid offer."""
from pathlib import Path
import numpy as np

from . import tt629_joint_projection as T
from .tt4_transfer_trial import _read, _write, _hash


def report():
    p = T.check()
    rows = []
    with np.load(T.MODEL) as data:
        model = dict(data)
    for i,c in enumerate(p["cases"]):
        f = T.ROOT/f"trial-{i:02}.json.gz"
        d = _read(f)
        assert d["protocol"]==_hash(T.PLAN) and i==d["i"]
        original = T.A.grade_record(c["origin"],c["point"])
        assert T.A.receipts.pair_result(original,c["leg"])==d["source"]
        row = dict(i=i,id=c["id"],source=d["source"],sha256=_hash(f),cpu=d["cpu"])
        for role,v in d["roles"].items():
            assert v["forecast"] and v["scorable"]
            assert v["target"]==T.A.receipts.pair_result(v,c["leg"]) and v["target"]["incoming"]==c["arrival"]
            step = T.T.OFFSET
            prior = v["public_suffix"][step-1]
            obs = v["public_suffix"][step]
            k = T.key(obs["x"],obs["q"],obs["ref"],prior["q"])
            calc = T.Prior(model["x"],model["y"]).predict(k)+T.kernel(k[None],model["keys"])[0]@model[role]
            np.testing.assert_allclose(calc.reshape(T.N,5)+obs["q"][:5],v["forecast"],atol=1e-12,rtol=0.)
            row[role] = v["target"]
        y,z = [np.array(d["roles"][k]["forecast"]) for k in T.ROLES]
        row["max_delta"] = float(np.max(abs(y-z)))
        rows.append(row)
    stats = {}
    for role in ("source",*T.ROLES):
        stats[role] = dict(legal=sum(r[role]["legal"] for r in rows),
            lost=[r["i"] for r in rows if r["source"]["legal"] and not r[role]["legal"]],
            saved=[r["i"] for r in rows if r[role]["legal"] and not r["source"]["legal"]],
            replies=sum(r[role]["powered"] for r in rows),
            next_legal=sum(r[role]["next_legal"] is True for r in rows),
            offered=sum(r[role]["next_legal"] is not None for r in rows))
    j = stats["joint"]
    passed = len(j["saved"])>=4 and len(j["lost"])<=1 and j["legal"]>=stats["single"]["legal"]+2 and (
        j["next_legal"]>=stats["source"]["next_legal"])
    result = dict(stats=stats,passed=passed,median_change=float(np.median([r["max_delta"] for r in rows])),
                  cpu=sum(r["cpu"] for r in rows))
    _write(T.ROOT/"summary.json",dict(result,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=rows))
    print(result)


if __name__=="__main__":
    report()
