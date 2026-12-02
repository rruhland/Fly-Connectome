"""Share the two exact, nested isolated flight horizons in the high-shot opponent."""
from collections import Counter
from contextlib import closing,contextmanager
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch

import numpy as np

from . import tt350_pooled_high as active
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt354_shared_far_flight")
BASE=active.solve


@contextmanager
def enabled(stats,compare=False):
    def shared(partner,*args,**kwargs):
        flight=partner.flight
        worker=flight._window
        # A single approach check normally asks the long question then the short
        # one immediately. Keep one most recent path, local to this solve.
        last_key=None
        last_path=None
        def window(p,v,w,side,bounced,horizon,*,min_y=None):
            nonlocal last_key,last_path
            if side!=-1 or bounced or min_y is None:
                return worker(p,v,w,side,bounced,horizon,min_y=min_y)
            key=np.asarray((p,v,w),dtype=np.float64).tobytes()
            if horizon==.9 and min_y>=-1.88 and key==last_key and len(last_path):
                # The kernel stops when it first passes min_y; outgoing vy
                # stays strictly negative. A late net can retroactively clear
                # the long result, so a zero-length long result must be rerun.
                steps=np.rint(last_path[:,0]/flight.dt).astype(int)
                ans=last_path[(steps<=round(horizon/flight.dt))&(last_path[:,2]>=min_y)].copy()
                stats["reused_short"]+=1
                if compare:
                    exact=worker(p,v,w,side,bounced,horizon,min_y=min_y)
                    if ans.shape!=exact.shape or ans.tobytes()!=exact.tobytes():
                        raise ValueError("Cached physical flight differs from the original short rollout")
                return ans
            result=worker(p,v,w,side,bounced,horizon,min_y=min_y)
            if horizon==.96 and min_y== -1.88:
                last_key,last_path=key,result
                stats["long"]+=1
            elif horizon==.9:
                stats["recomputed_short"]+=1
            return result
        with patch.object(flight,"_window",window):
            return BASE(partner,*args,**kwargs)
    with patch.object(active,"solve",shared):
        yield


def run():
    p=_read(active.PLAN); original=_read(active.narrow.prior.PLAN)
    rows=[];ROOT.mkdir(exist_ok=True,parents=True)
    # Include a confirmed high delivery and a distinct ordinary fallback.
    cases=[next(c for c in p["openings"] if c["id"]==i) for i in (4944,7764)]
    protocol=dict(ids=[c["id"] for c in cases],sources={str(f):_hash(f) for f in
                  (Path(__file__),active.PLAN,Path(active.__file__),Path(active.narrow.__file__))},
                  method="Verify every reused short flight byte-for-byte on 7764, then compare two intact points with reversed order. Exclude arena construction and first compilation from timings. Preserve original controls, native events, actual high receipts, placements and candidate choices.")
    plan=ROOT/"protocol.json"
    if plan.exists() and _read(plan)!=protocol:raise ValueError("Benchmark changed")
    _write(plan,protocol)
    active.narrow.prior.rank.compiled()
    with active.narrow.prior.centered(original["ready"]),closing(active.OP.arena()) as a:
        active.setup(a,0)
        for c,role in [(cases[1],"audit"),(cases[0],"plain"),(cases[0],"reuse"),(cases[1],"reuse"),(cases[1],"plain")]:
            from contextlib import nullcontext
            a.partner.attempts=[];a.partner.high_log=[]
            stats=Counter();reference=_read(active.ROOT/f"opening-{c['id']}.json.gz")
            ctx=nullcontext() if role=="plain" else enabled(stats,compare=role=="audit")
            with ctx,patch.object(active.narrow.prior.mechanics,"_flight_approx",active.narrow.prior.rank.approximate):
                t=process_time();w=perf_counter()
                r=active.narrow.prior.station.play(a,c,original["shots"][str(c["id"])])
                cpu=process_time()-t;wall=perf_counter()-w
            for field in ("events","placements","actions","observations","score"):
                if digest_json(r[field])!=digest_json(reference["point"][field]):
                    raise ValueError(f"Altered {field} in {role}")
            if a.partner.high_log!=reference["search"]:
                raise ValueError("Candidate opportunities or selection changed")
            rows.append(dict(id=c["id"],role=role,cpu=cpu,wall=wall,windows=stats,
                             events=digest_json(r["events"]),search=digest_json(a.partner.high_log)))
            _write(ROOT/"results.json",dict(protocol=_hash(plan),rows=rows,complete=len(rows)==5))
            print(c["id"],role,round(cpu,3),round(wall,3),dict(stats),flush=True)


if __name__=="__main__":
    run()
