"""Audit archived prefixes, public onsets and training-only teacher outcomes."""
from pathlib import Path

from . import tt618_teaching_window as T
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


def report():
    p = T.check()
    results = {}
    for role,(lo,hi) in T.ROLES.items():
        rows = []
        for i,c in enumerate(p["cases"]):
            f = T.ROOT/f"{i:02}-{role}.json.gz"
            z = _read(f)
            old = _read(Path(c["origin"]))["points"][0]
            assert z["protocol"]==_hash(T.PLAN) and z["id"]==c["id"] and z["role"]==role
            assert z["onset"]==old["windows"][0]["t"]==old["credit"][0]["onset"]
            assert z["prefix"]==digest_json(old["actions"][:z["onset"]+lo])
            assert z["actions"][:z["onset"]+lo]==old["actions"][:z["onset"]+lo]
            assert c["arrival"]==T.A.receipts.arrival(z["events"],z["placements"]["delivered"][0])
            assert z["calls"]==list(range(lo,hi,5))
            assert z["earned"]==rally_outcomes(z["events"])[0]["legal"]
            assert c["paid"]==old["credit"][0]["legal"]
            rows.append(dict(index=i,id=z["id"],prior=c["paid"],paid=z["earned"],cpu=z["cpu"],
                             choices=[n.get("chosen") for n in z["notes"]],sha256=_hash(f)))
        fixed = sum(r["paid"] and not r["prior"] for r in rows)
        kept = sum(r["paid"] and r["prior"] for r in rows)
        results[role] = dict(fixed=fixed,kept=kept,rows=rows,cpu=sum(r["cpu"] for r in rows),
                             passes=(fixed>=5 and kept>=5) if role=="whole" else (fixed>=4 and kept==6))
        print(role,fixed,kept,round(results[role]["cpu"],1))
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),results=results))


if __name__=="__main__":
    report()
