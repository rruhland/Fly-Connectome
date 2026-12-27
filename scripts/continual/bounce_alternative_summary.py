"""CL1770. Score the complete first-attempt panel without simulator imports."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import bounce_alternative as study
from . import bounce_alternative_observer as audit
from .bounce_alternative_trial import FIRST, SERIES, MODES, ROOT

OUT = ROOT/"observer.json"
BLOCK = 4
FILES = [audit.path(j,j+BLOCK) for j in range(0,2*SERIES,BLOCK)]
SCORES = ("hits","high","velocity","strong_velocity","clock","strong_clock")


def pins(paths):
    return {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}


def compare(rows,key):
    score = np.array([[np.min(r[k][key]) for k in MODES] for r in rows])
    a,b = score.T
    delta = a-b
    return dict(total=score.sum(0),median=np.median(score,axis=0),
                reached=[(score>=j).sum(0) for j in (1,2,3,4,8)],
                gained=delta.clip(min=0).sum(),lost=(-delta).clip(min=0).sum(),
                displaced=((a==0)&(b>0)).sum(),won=((a>0)&(b==0)).sum(),
                gains=[r["seed"] for r,d in zip(rows,delta,strict=True) if d>0],
                losses=[r["seed"] for r,d in zip(rows,delta,strict=True) if d<0],
                delta=delta.sum(),omit=delta.sum()-delta.max(initial=0))


def motion(rows):
    subset = [r for r in rows if all(r[k]["motion"] and
              all(r[k]["motion"][axis]["jerk_per_speed"] is not None
                  for axis in ("issued","measured")) for k in MODES)]
    seconds = np.array([r["common"]/30. for r in subset])
    out = dict(eligible=len(subset),seconds=seconds.sum())
    for k in MODES:
        ends = [r[k]["end"] for r in rows if r[k]["end"]]
        out[k] = dict(stops=len(ends),extended=sum(e["extended"]>0 for e in ends),
                      peak=max((e["travel"] for e in ends),default=None),
                      excess=sum(bool(r[k]["excess"]) for r in rows))
        for axis in ("issued","measured"):
            common = [r[k]["motion"][axis] for r in subset]
            speeds = {}
            for field in ("speed","jerk_per_speed"):
                speeds[field] = np.average([s[field] for s in common],weights=seconds) if common else None
            out[k][axis] = dict(**speeds,matched=sum(s["fast"] for s in common),
                full=sum(r[k]["full_motion"][axis]["fast"] for r in rows if r[k]["full_motion"]))
    return out


def summary(rows):
    stats = {key:compare(rows,key) for key in SCORES}
    stats.update(n=len(rows),active=[sum(r[k]["active"] for r in rows) for k in MODES],
                 changed=sum(r["first"] is not None for r in rows),
                 images=sum(r["first_image"] is not None for r in rows),motion=motion(rows),
                 updates=[sum(r["proof"][k]["updates"] for r in rows) for k in MODES])
    return stats


def main():
    rows = []
    cpu = 0.
    for p in FILES:
        batch = json.loads(gzip.decompress(p.read_bytes()))
        assert pins(map(Path,batch["pins"])) == batch["pins"]
        cpu += batch["generation"]+batch["verification"]
        rows.extend(batch["rows"])
    assert [r["seed"] for r in rows] == list(range(FIRST,FIRST+2*SERIES))
    holds = [r for r in rows if r["level"] is None]
    assert len(holds)==4
    decisions = [sum(r["proof"][k]["decisions"] for r in holds) for k in MODES]
    offers = [r for r in rows if r["level"] is not None]
    stats = {key:summary([r for r in offers if r["series"]==j])
             for j,key in enumerate(("similar","mixed"))}
    stats.update(all=summary(offers))
    full = stats["all"]
    passed = bool(full["velocity"]["omit"]>=2 and not any(decisions)
                  and all(full[k]["delta"]>=0 for k in SCORES))
    output = dict(modes=MODES,stats=stats,holds=decisions,passed=passed,
                  cpu=cpu+study.cpu(),pins=pins([Path(__file__),Path(audit.__file__),*FILES]))
    with OUT.open("x") as f:
        json.dump(output,f,allow_nan=False,default=lambda v:v.tolist())
        f.write("\n")
    print(output["cpu"],passed,full)


if __name__=="__main__":
    main()
