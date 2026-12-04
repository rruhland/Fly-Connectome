"""Compare physically scored demonstrations, increments and subsequent held plays."""
import numpy as np
from statistics import median

from . import tt462_streak_witness as native
from . import tt483_local_servo as prior
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write


def tally(root, cards, roles, tag):
    rows=[]
    for card in cards:
        scores={}
        openings=[]
        for role in roles:
            tape=_read(root/f"{tag}-{card['id']}-{role}.json.gz")
            s=native.native_stats(tape["events"])
            if (s["near"],s["answered"])!=(tape["summary"]["legal"],tape["summary"]["powered"]):
                raise ValueError("Native re-count differs from experiment")
            offered=tape["placements"]["delivered"]
            openings.append(offered[0]["near_bounce"] if offered else None)
            scores[role]=dict(legal=s["near"],answered=s["answered"],opening_paid=bool(s["near"]),
                              delivered=s["far"],ticks=tape["summary"]["ticks"],cpu=tape["summary"].get("pupil_cpu_s"))
        exact=len({digest_json(b) for b in openings})==1
        if any((b is None)!=(openings[0] is None) for b in openings):
            raise ValueError("Opening availability changed")
        if not exact:
            for b in openings[1:]:
                for k in ("step","time","ball","velocity","spin","location"):
                    if not np.allclose(b[k],openings[0][k],atol=1e-9,rtol=0):
                        raise ValueError(f"Measured opening differs in {k}")
        rows.append(dict(id=card["id"],width=card["exposure"],offered=bool(openings[0]),opening_exact=exact,roles=scores))
    by_role={}
    for role in roles:
        points=[r["roles"][role] for r in rows]
        values=[p["legal"] for p in points]
        by_role[role]=dict(points=len(rows),total=sum(values),median=median(values),best=max(values),
                           zeros=values.count(0),no_feed=sum(not r["offered"] for r in rows),
                           powered=sum(p["answered"] for p in points),scores=values)
    return dict(rows=rows,roles=by_role)


if __name__=="__main__":
    root=prior.ROOT
    p=_read(root/"protocol.json")
    _write(root/"results.json",{tag:tally(root,p[tag],("direct","early","carried"),tag)
                                for tag in ("sources","assessment")})
