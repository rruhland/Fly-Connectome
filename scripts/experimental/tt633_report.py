"""Audit all six early/late combinations on the original historical approaches."""
from pathlib import Path

from . import tt633_crossover as T, tt612_report as signed
from .tt4_transfer_trial import _read, _write, _hash


def report():
    p = T.check()
    rows = []
    for c in p["cases"]:
        src = T.A.grade_record(c["origin"],c["point"])
        row = dict(id=c["id"],stock=T.A.receipts.pair_result(src,c["leg"]),hashes={},cpu=0.)
        assert not row["stock"]["legal"]
        old = {}
        for name in T.T.ROLES:
            r = _read(T.demo(c,name))
            old[name] = r["actual_suffix"]
            row[name] = r["target"]
            assert r["target"]==T.A.receipts.pair_result(r,c["leg"])
        for role in T.ROLES:
            f = T.ROOT/f'{c["id"]}-{role}.json.gz'
            r = _read(f)
            assert r["protocol"]==_hash(T.PLAN) and r["mode"]==role and r["scorable"]
            assert r["target"]==T.A.receipts.pair_result(r,c["leg"])
            assert r["cut"]["t"]==c["onset"] and r["target"]["incoming"]==c["arrival"]
            expected = T.blocks(role,**old)
            assert len(r["actual_suffix"])>=20
            exit_tick = next((i for i,z in enumerate(r["public_suffix"]) if z["x"] and z["x"][4]>.85),20)
            row.setdefault("exit_overrides",{})[role] = max(20-exit_tick,0)
            for j,rate in enumerate(expected):
                if rate is not None and j<exit_tick:
                    assert r["actual_suffix"][j]==rate
                else:
                    assert r["public_suffix"][j]["change"]==0
            assert all(z["change"]==0 for z in r["public_suffix"][20:])
            row[role] = r["target"]
            row["hashes"][role] = _hash(f)
            row["cpu"] += r["cpu_s"]+(r["setup"] if role==T.ROLES[0] else 0.)
        rows.append(row)
    stats = {}
    for name in ("stock","late","whole",*T.ROLES):
        a = [r for r in rows if r[name]["legal"]]
        stats[name] = dict(saved=[v["id"] for v in a],lost=[],answered=sum(v[name]["powered"] for v in a),
                           following=sum(v[name]["next_legal"] is True for v in a))
    allwins = set(stats["whole"]["saved"])
    wins = {k:sorted(allwins.intersection(stats[k]["saved"])) for k in T.ROLES}
    decision = "prep" if len(wins["prep"])>=4 else "finish" if len(wins["finish"])>=4 else "combined"
    neither = sorted(allwins.difference(wins["prep"],wins["finish"]))
    print(stats,wins,decision,neither,flush=True)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=rows,
          stats=stats,decision=decision,neither=neither,cpu=sum(r["cpu"] for r in rows)))
    return stats


if __name__=="__main__":
    signed.signed_changed(T,report(),T.ROLES)
