"""After-the-fact geometry on missing third returns. Never passed to a motor."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import speed_curve_report as r, field_court as c


def geometry(sample):
    n = sample[c.NORMAL]
    d = sample[c.BALL]-sample[c.FACE]
    x = np.array([n[2],0.,-n[0]])
    x /= np.linalg.norm(x)
    y = np.cross(n,x)
    along = d@n
    radial = np.linalg.norm(d-along*n)
    return np.array([d@x,d@y,radial,along-.026])*1.e3


def inspect(p,record):
    samples = c.Court(p).advance(np.array([record["command"]]),dense=True)[0].reshape(-1,26)
    hits = c.contacts(samples)
    np.testing.assert_array_equal(hits,record["hits"])
    assert record["power"]==2 and len(hits)==3
    last = np.flatnonzero(samples[:,c.CLOSING]>0)[-1]
    out = dict(at_last=geometry(samples[last]).tolist())
    stopped = np.flatnonzero(samples[:,c.LIVE]==0)
    if not len(stopped):
        return dict(out,cause="horizon")
    i = int(stopped[0])
    assert i>last
    a,b = geometry(samples[i-1]),geometry(samples[i])
    elapsed = float(samples[i,c.TIME]-samples[last,c.TIME])
    if a[3]>=0 and b[3]<0 and b[2]>76.:
        cause = "outside"
    elif a[3]>=0 and b[3]<0 and elapsed<.045:
        cause = "early"
    elif samples[i,14]<-.08:
        cause = "floor"
    else:
        cause = "unclassified"
    return dict(out,cause=cause,at_loss=b.tolist(),elapsed=elapsed,
                during=bool(samples[i,c.TIME]<=record["end"]/30.+1.e-8))


def summarize(details):
    outside = [d for d in details if d["cause"]=="outside"]
    result = dict(n=len(details),causes=dict(Counter(d["cause"] for d in details)))
    if outside:
        before,after = (np.array([d[k] for d in outside]) for k in ("at_last","at_loss"))
        result.update(before=np.median(abs(before),axis=0).tolist(),
                      after=np.median(abs(after),axis=0).tolist(),
                      radius_mm=np.quantile(after[:,2],[.1,.5,.9]).tolist(),
                      x_larger=int((abs(after[:,0])>abs(after[:,1])).sum()),
                      x_out=int((abs(after[:,0])>76.).sum()),
                      y_out=int((abs(after[:,1])>76.).sum()),
                      active=sum(d["during"] for d in outside))
    return result


def main():
    t0 = process_time()
    source = r.ROOT/"steady.json.gz"
    panel = r.compare.read(source)
    result = {}
    for key in ("curve","carry","reset"):
        details = []
        for i,game in enumerate(panel["games"][key]):
            world = panel["worlds"][i]
            if world["group"] not in r.score.design.FITTED:
                continue
            for j,row in enumerate(game):
                if row["power"]==2 and len(row["hits"])==3:
                    details.append(dict(i=i,j=j,family=world["group"],**inspect(world["params"][j],row)))
        result[key] = dict(summary=summarize(details),events=details)
        print(key,result[key]["summary"],flush=True)
    paths = [Path(__file__),source,r.ROOT/"LOSSES.md",r.ROOT/"inputs.sha256"]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    with (r.ROOT/"losses.json").open("x") as f:
        json.dump(dict(details=result,pins=pins,cpu=process_time()-t0),f,allow_nan=False,indent=1)


if __name__=="__main__":
    main()
