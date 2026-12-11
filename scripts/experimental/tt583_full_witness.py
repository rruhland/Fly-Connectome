"""Reapply signed direct commands for a representative rescue, regression and long fresh gain."""
import os
from unittest.mock import patch

from . import tt462_streak_witness as witness
from . import tt568_opening_departures as opening
from . import tt583_center_whole as study
from .tt4_transfer_trial import _read, _write, _hash


def verify():
    whole = study.whole
    os.sched_setaffinity(0, {1})
    deck = _read(whole.PLAN)["deck"]
    ready = _read(whole.A.S.C.NEAR.source.PLAN)["ready"]
    cases = []
    with (whole.A.S.C.speed.fast_court(), witness.court(ready) as (arena, cad),
          whole.A.S.C.NEAR.local.partner.enabled([]), patch.object(whole.A.S.M.C.core, "draw", whole.A.DRAW)):
        for raw in (2755, 9044, 9769):
            index = next(i for i, c in enumerate(deck["assessment"]) if c["id"] == raw)
            pair = {}
            first = {}
            for role in ("stock", "center"):
                source = whole.path("fresh", index, role)
                tape = _read(source)
                whole.A.S.match.verify_stream(tape, deck, index)
                first[role] = opening.first_arrival(tape)
                count = 0
                records = []
                for point in tape["points"]:
                    record = witness.replay_point(arena, cad, point, role)
                    count = witness.validate_record(record, point, count)["closing"]
                    if not record["clearance"]["clear"]:
                        raise ValueError("Articulated-body clearance failed")
                    records.append(record)
                if not tape["complete"] or count != tape["returns"]:
                    raise ValueError("Incomplete or mismatched full streak")
                pair[role] = dict(count=count, records=records, source=_hash(source))
            if first["stock"]["incoming"] != first["center"]["incoming"]:
                raise ValueError("Compared first playable flights differ")
            cases.append(dict(id=raw, first=first, roles=pair))
            print(raw, [r["count"] for r in pair.values()], flush=True)
    _write(whole.ROOT / "independent-full-witness.json.gz", dict(cases=cases, checkpoint=_hash(study.PLAN)))


if __name__ == "__main__":
    verify()
