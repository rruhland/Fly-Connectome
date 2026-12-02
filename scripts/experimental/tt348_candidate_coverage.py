"""Observe other positively demonstrated high patches on the already tried far motions."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import tt348_adaptive_far as search
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=search.ROOT
stock=search.STOCK


def run():
    protocol=_read(search.PLAN)
    experiment=_read(search.prior.PLAN)
    atlas=stock.atlas()
    keys=[k for k in atlas.all if k[1]>=25]
    for card in protocol["cards"][:4]:
        ident=card["id"]
        target=ROOT / f"{ident}-full-coverage.json"
        if target.exists():
            continue
        tape=ROOT / f"{ident}.json.gz"
        expected=_read(tape)["point"]
        with search.prior.centered(experiment["ready"]),closing(stock.arena()) as a:
            a.partner=search.Opponent(a,fallback=True)
            a.partner.attempts=[]
            original=a.partner.flight.outgoing
            counts=Counter(); highest=None; evidence=[]; totals=Counter(); unique=set()
            def observe(*args):
                nonlocal highest
                path=original(*args)
                # Only the direct trial trajectory, not the separate finalist check or fallback.
                frame=sys._getframe(1)
                if frame.f_code is not search.high_plan.__code__:
                    return path
                counts["tested_departures"]+=1
                if len(path):
                    counts["ordinary_nonempty_paths"]+=1
                identity=np.asarray(args[:3],dtype=np.float64).tobytes()
                if identity in unique:
                    return path
                unique.add(identity)
                counts["unique_departures"]+=1
                bounce=stock.native_bounce(a.partner.flight,args[:3],half_width=a.table_half_width,
                                           half_length=a.table_half_length)
                if bounce is None:
                    return path
                counts["legal_first_bounce"]+=1
                extended=a.partner.flight._window(*args[:3],-1,False,.96,min_y=-1.88)
                reach=extended[(extended[:,2]>=stock.DEPTH[0])&(extended[:,2]<stock.DEPTH[-1])]
                if not len(reach):
                    return path
                counts["reached_depth"]+=1
                z=float(reach[:,3].max())
                highest=z if highest is None else max(highest,z)
                if z<1.25:
                    return path
                counts["high_in_depth"]+=1
                proofs=[p for k in keys if (p:=atlas.screen(extended,k))]
                if proofs:
                    counts["any_high_patch"]+=1
                    req=a.partner.requests[-1]
                    if any(p["cell"]==list(frame.f_locals["cell"]) for p in proofs):
                        counts["requested_cell_no_target_margin"]+=1
                    totals.update(tuple(p["cell"]) for p in proofs)
                    evidence.append(dict(option=req["target"],proofs=proofs,
                                         native_first_bounce=bounce.tolist(),start=[v.tolist() for v in args[:3]]))
                return path
            with patch.object(a.partner.flight,"outgoing",observe),patch.object(
                    search.prior.mechanics,"_flight_approx",search.prior.rank.approximate):
                row=search.prior.station.play(a,card,experiment["shots"][str(ident)])
            if any(digest_json(row[k])!=digest_json(expected[k]) for k in ("events","placements","actions")):
                raise ValueError("Passive candidate inspection changed live play")
            _write(target,dict(id=ident,source=_hash(tape),script=_hash(Path(__file__)),counts=dict(counts),
                               highest_in_depth=highest,cells=[dict(cell=list(k),count=n) for k,n in sorted(totals.items())],
                               witnesses=evidence))
            print(ident,dict(counts),highest,flush=True)

if __name__=="__main__":
    run()
