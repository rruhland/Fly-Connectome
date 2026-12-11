"""Reconcile decision windows and physical continuation for all nine hard arrivals."""
from pathlib import Path
from . import tt627_delayed_teacher as T
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def report():
    p = T.check()
    stats = {}
    records = []
    for role,begin in T.ROLES.items():
        rows = []
        for c in p["cases"]:
            f = T.ROOT/f'{c["id"]}-{role}.json.gz'
            r = _read(f)
            assert r["protocol"]==_hash(T.PLAN) and r["role"]==role
            src = T.A.grade_record(c["origin"],c["point"])
            t = r["cut"]["t"]
            assert t==c["onset"] and r["cut"]["prefix"]==digest_json(src["actions"][:t])
            assert r["actual_suffix"][:begin]==src["actions"][t:t+begin]
            assert [z["j"] for z in r["logs"]]==list(range(begin,begin+len(r["logs"])))
            assert [z["issued"] for z in r["logs"]]==r["actual_suffix"][begin:20]
            assert all(begin<=v<20 for v in r["calls"])
            v = T.A.receipts.pair_result(r,c["leg"])
            assert v==r["target"] and v["incoming"]==c["arrival"]
            rows.append(dict(id=c["id"],role=role,sha256=_hash(f),target=v,cpu=r["cpu"],calls=r["calls"],
                             choices=[n.get("chosen") for n in r["notes"]]))
        records.extend(rows)
        stats[role] = dict(saved=[r["id"] for r in rows if r["target"]["legal"]],
                           answered=sum(r["target"]["powered"] for r in rows),
                           offered=sum(r["target"]["next_legal"] is not None for r in rows),
                           following=sum(r["target"]["next_legal"] is True for r in rows),
                           calls=sum(len(r["calls"]) for r in rows),cpu=sum(r["cpu"] for r in rows))
    a,b = [len(stats[k]["saved"]) for k in T.ROLES]
    print(stats)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),stats=stats,
                                      rows=records,late_viable=a>=6,early_help=b>=6 and b-a>=3))


if __name__=="__main__":
    report()
