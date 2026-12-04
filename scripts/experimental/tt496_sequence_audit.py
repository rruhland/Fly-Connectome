"""Audit exact common incoming balls and whole-point effects from frozen TT496 tapes."""

import numpy as np

from . import tt496_observed_sequence as study
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


def compare():
    plan = study.seal()
    source_hash = _hash(study.PLAN)
    sentinels = [_read(study.ROOT / f"sentinel-{part}.json") for part in ("before", "after")]
    if not all(all(p["parity"].values()) for p in sentinels):
        raise ValueError("Native reset/actor parity failure")
    rows = []
    for c in plan["held"]:
        files = [study.ROOT / f"held-{c['id']}-{name}.json.gz" for name in ("residual", "sequence")]
        a, b = [_read(f) for f in files]
        if any(g["card"] != c or g["plan"] != source_hash for g in (a, b)):
            raise ValueError("Result from a different branch or game")
        da, db = [g["placements"]["delivered"] for g in (a, b)]
        credit = [rally_outcomes(g["events"]) for g in (a, b)]
        paid = [sum(r["legal"] for r in group) for group in credit]
        answered = [sum(r["powered"] for r in group) for group in credit]
        winners = [sum(r["won_on_return"] for r in group) for group in credit]
        if any(n != g["summary"]["legal"] for n, g in zip(paid, (a,b))):
            raise ValueError("Public credit and native summary disagree")
        exact = []
        for x, y in zip(da, db):
            if arrival(a["events"], x) != arrival(b["events"], y):
                break
            exact.append(dict(index=len(exact)+1,
                              touched=[d["near_contact"] is not None for d in (x, y)],
                              legal=[d["near_landed"] for d in (x, y)]))
        n = min(len(g["commands"]) for g in (a,b))
        u = [np.asarray(g["commands"][:n]) for g in (a,b)]
        v = np.flatnonzero(np.max(abs(u[0]-u[1]), axis=1) > 1e-9)
        def fault(g):
            t = g["summary"]["terminal"]
            return t["reason"] if t["kind"]=="point" and t["winner"]==-1 else None
        rows.append(dict(id=c["id"], exposure=c["exposure"], paid=paid, answered=answered,
                         won_on_return=winners, offers=[len(da),len(db)], exact_prefix=exact,
                         first_changed_clock=int(v[0]) if len(v) else None,
                         history_clocks=b["history_clocks"], fault=[fault(a),fault(b)],
                         tapes={f.name:_hash(f) for f in files}))
    _write(study.ROOT / "exact-pairs.json", dict(plan=source_hash, rows=rows))
    return rows


if __name__ == "__main__":
    compare()
