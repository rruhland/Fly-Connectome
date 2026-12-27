"""CL1909. Aggregate the four physical histories explicitly, six offers each."""
from pathlib import Path
from hashlib import sha256
import json
import gzip
import numpy as np

ROOT = Path("artifacts/cl1909_motion_return")
RESULT = ROOT/"results.json.gz"
ROLES = ("base","recent","rehearsal")


def summarize(rows,k):
    counts = np.array([r[k]["n"] for r in rows]).reshape(4,6)
    ref = np.array([r["base"]["n"] for r in rows]).reshape(4,6)
    delta = (counts-ref).sum(1)
    by_level = {}
    for level in (.54,.62):
        offers = [r[k] for r in rows if r["level"]==level]
        by_level[str(level)] = dict(n=sum(s["n"] for s in offers),opens=sum(s["n"]>0 for s in offers),
                                    high=sum(s["high"] for s in offers))
    complete = [r[k]["complete"] for r in rows if r[k]["complete"] is not None]
    return dict(history=counts.sum(1),block=counts.sum(0).reshape(3,2).sum(1),first=counts[:,0],
                groups=delta,omit=delta.sum()-max(delta),levels=by_level,
                seconds=sum(r[k]["stop"]-r["start"] for r in rows if r["start"] is not None)/30.,
                changed_vision=sum(r[k]["first_visual"] is not None for r in rows),
                frozen=sum(r[k]["fixed"]["n"] for r in rows),tail=np.mean(complete))


def main():
    d = json.loads(gzip.decompress(RESULT.read_bytes()))
    assert [r["i"] for r in d["rows"]]==list(range(24))
    stats = {k:summarize(d["rows"],k) for k in ROLES}
    pins = {str(p):sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),RESULT)}
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(stats=stats,pins=pins),f,indent=2,allow_nan=False,default=lambda v:v.tolist())
        f.write("\n")


if __name__=="__main__":
    main()
