"""Compare direct action cost on identical public trajectories, excluding policy initialization."""
from pathlib import Path
from time import process_time

import numpy as np

from . import tt503_factored_servo as study
from .tt4_transfer_trial import _hash, _read, _write


def benchmark():
    plan=study.seal()
    rail_path=Path("artifacts/tt499_predictive_state/static-geometry.json")
    rails=_read(rail_path)
    bounds=[np.asarray(rails[k]) for k in ("stride","low","high")]
    source=Path("artifacts/tt488_shadow_dagger")
    receipts=sorted(source.glob("fresh-point-*-initial-*.json.gz"))
    if len(receipts)!=12:
        raise ValueError("Require the complete prior observation sample")
    records=[_read(f)["public"] for f in receipts]
    times={}
    for role in ("residual","pooled","phased"):
        per_clock=[];max_base_error=0.
        for rows in records:
            cls=study.base.Player if role=="residual" else study.Player
            actor=cls(role)
            for z in rows:
                x=None if z["x"] is None else np.array(z["x"])
                q,ref=np.array(z["q"]),np.array(z["ref"])
                start=process_time()
                u=actor.command(x,q,ref,*bounds)
                per_clock.append(process_time()-start)
                if not np.all(np.isfinite(u)) or np.any(abs(u)>.8+1e-12):
                    raise ValueError("Infeasible action")
                if role=="residual":
                    max_base_error=max(max_base_error,float(abs(u-z["u"]).max()))
        if max_base_error>1e-10:
            raise ValueError(f"Incumbent actions failed to match the archived receipt: {max_base_error}")
        ms=1e3*np.asarray(per_clock)
        times[role]=dict(clocks=len(ms),mean_ms=float(ms.mean()),median_ms=float(np.median(ms)),
                         p95_ms=float(np.percentile(ms,95)),max_ms=float(ms.max()))
    _write(study.ROOT/"control-cost.json",dict(rows=times,plan=_hash(study.PLAN),weights=_hash(study.WEIGHTS),
              note="Single-thread process CPU; public feature/actor calls only. Native rendering and partner costs "
              "are shared and excluded. Incumbent controls match the original recorded actions.",
              rails=_hash(rail_path),public_tapes={str(p):_hash(p) for p in receipts}))


if __name__=="__main__":
    benchmark()
