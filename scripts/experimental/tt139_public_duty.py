"""Upper-bound a causal outbound capture gate on the recorded public RGB centers."""

from collections import Counter
from pathlib import Path

import numpy as np

from . import tt139_observer_profile as archive
from .tt4_transfer_trial import _hash,_read,_write
from .tt75_dense_fit import DenseFlight

SETTINGS=Path("artifacts/tt75/forward-only/fresh-dense.protocol.json")
OUT=archive.ROOT/"public-duty-screen.json"
STOP_Y=.50
MIN_OUTBOUND=1.10


def rest(prior):
    return prior is not None and STOP_Y>prior[1]>-1.60 and prior[4]>MIN_OUTBOUND


def run():
    a=_read(archive.SOURCE);settings=_read(SETTINGS)["settings"]; rows=[]
    for card,r in zip(a["cards"],a["rows"]):
        f=r["forward_observer"];pts=f["public_points"];act=f["decisions"]
        fit={mode:DenseFlight(1/120,settings) for mode in ("reference","duty")}
        counters=Counter();scatter=[];ptr=0;search={s["tick"] for s in r["searches"]}
        for j,d in enumerate(act):
            now=j/60
            while ptr<len(pts) and pts[ptr]["time"]<=now+1e-9:
                sample=pts[ptr];ptr+=1
                # Exposure at the exact boundary happens during the prior
                # control action. Never consult this control's new image.
                past=int(np.ceil(sample["time"]*60 - 1e-7))-1
                paused=past>=0 and rest(act[past]["prior"])
                q=None if sample["point"] is None else np.asarray(sample["point"])
                fit["reference"].ingest(sample["time"],q)
                if not paused:
                    fit["duty"].ingest(sample["time"],q)
                counters["seen"]+=1;counters["potentially_omitted"]+=paused
            one,two=(m.fit(now) for m in fit.values())
            old=d["belief"] if d["forward_source"]=="upgraded" else None
            if one and not(-.85>one[0][0][4] and 0<=now-one[1].time<=.245):one=None
            if two and not(-.85>two[0][0][4] and 0<=now-two[1].time<=.245):two=None
            counters["archive_fit_disagrees"]+=not (old is None and one is None or old is not None and one is not None and np.allclose(old,one[0][0],rtol=0,atol=1e-12))
            if j not in search:continue
            counters["searched"]+=1
            if one is not None:counters["reference_dense_at_search"]+=1
            if two is not None:counters["duty_dense_at_search"]+=1
            counters["fallback_changed_at_search"]+=bool((one is None)!=(two is None))
            if one is not None and two is not None:
                (pv,w),(new,nw)=one[0],two[0]
                stamp=one[1].bounce==two[1].bounce
                if (not np.array_equal(pv,new) or not np.array_equal(w,nw) or not stamp):
                    counters["nonidentical_dense_at_search"]+=1
                scatter.append(float(np.max(np.abs((new-pv)[:3]))))
        rows.append(dict(id=card["id"],counts=dict(counters),max_xyz_error_at_same_support_m=max(scatter,default=0.)))
    total=Counter()
    for r in rows:total.update(r["counts"])
    _write(OUT,dict(source=_hash(archive.SOURCE),stop_y_m=STOP_Y,min_v_y=MIN_OUTBOUND,rows=rows,pooled=dict(total),
         scope="Uses fixed real optical centers of retained exposures. It is an optimistic estimate of causally relaxing direction/phase collection, not raster/detector or policy parity. It cannot model crop aim drift or force-wide timing after omitted renders; it is not deployment evidence."))
    print(dict(total),flush=True)


if __name__=="__main__":run()
