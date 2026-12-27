"""CL1885. Summarize attainable joint outcomes without combining different witnesses."""
from collections import Counter
import gzip
import json

import numpy as np

from .short_lift import ROOT, CUTS


def read(name):
    return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))


def evaluate(row, group, cut, use):
    b = group.get("batches",{}).get(cut)
    if b is None:
        return None
    idx = np.arange(len(b["powers"]))[use]
    n = np.asarray(b["powers"])[idx]
    h = np.asarray(b["hits"])[idx]
    success = np.asarray(b["witnesses"],dtype=int)
    chosen = np.isin(success,idx)
    robust = np.asarray(b["floors"])[chosen]>=2
    strong = np.asarray(b["strong"])[chosen]>=2
    live = (h[:,1,3]>0)&(h[:,1,3]<row["stop"]/30)
    fast = live&(h[:,1,0]>.05)
    valid = np.asarray(b["conditional"])[idx]
    changed_initial = np.any(abs(h[:,0]-row["online"]["hits"][0])>1.e-7,axis=1)
    return dict(seed=row["seed"], n=n.max(), opening=bool(np.any(n>=1)), pair=bool(np.any(n>=2)),
                third=bool(np.any(n>=3)), rises=bool(np.any(np.asarray(b["pair_rises"])[idx])),
                speeds=bool(np.any(np.asarray(b["pair_speeds"])[idx])), speed=bool(fast.any()),
                robust=bool(robust.any()), strong=bool(strong.any()), unchanged_initial=bool(((n>=2)&~changed_initial).any()),
                qualified_first_mm=1000*h[fast,1,1].max() if fast.any() else None,
                qualified_second_mm=1000*h[valid,2,1].max() if valid.any() else None,
                attempts=len(idx), pair_count=int(sum(n>=2)), robust_count=int(robust.sum()),
                strong_count=int(strong.sum()), unique=b["unique"] if len(idx)==len(b["powers"]) else None)


def totals(values):
    valid = [r for r in values if r]
    out = dict(available=len(valid))
    for key in ("opening","pair","third","speed","speeds","rises","robust","strong","unchanged_initial",
                "attempts","pair_count","robust_count","strong_count"):
        out[key] = sum(v[key] for v in valid)
    out["max"] = max((r["n"] for r in valid),default=0)
    out["unique"] = sum(r["unique"] or 0 for r in valid)
    return out


def summary(data):
    lib = data["results"]
    ext = data["extremes"]
    results = {}
    for name,group,sel in (("all",lib,slice(None)),("prior",lib,slice(3,None)),("prior_on_time",lib,slice(3,None,3)),
                           ("prior_advance",lib,slice(4,None,3)),("prior_delay",lib,slice(5,None,3)),
                           ("self",lib,slice(3)), ("extreme",ext,slice(None)), ("positive",ext,slice(294)),
                           ("negative",ext,slice(294,None))):
        table = {}
        for cut in CUTS:
            values = [evaluate(r,g,cut,sel) for r,g in zip(lib["rows"],group["rows"],strict=True)]
            table[cut] = dict(all=totals(values),slots=[totals(values[i::4]) for i in range(4)],
                              bands=[totals([v for r,v in zip(lib["rows"],values,strict=True) if r["band"]==i])
                                     for i in range(6)], rows=values)
        results[name] = table
    for name in ("online","fixed"):
        results[name] = dict(failures=Counter(str(r[name]["failure"]) for r in lib["rows"]),
                             n=sum(r[name]["n"] for r in lib["rows"]))
    yield_table = []
    for i,seed in enumerate(lib["library"]):
        out = dict(seed=seed)
        for cut in CUTS:
            sample = [evaluate(r,r,cut,slice(3*(i+1),3*(i+2))) for r in lib["rows"]]
            out[cut] = totals(sample)
        yield_table.append(out)
    results["donors"] = yield_table
    return results


def main():
    data = {k:read(k) for k in ("results","extremes")}
    out = summary(data)
    (ROOT/"summary.json").write_text(json.dumps(out,allow_nan=False,default=lambda z:z.tolist(),
                                             separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
