"""CL1861. Withhold physical contacts until public optical lessons have been extracted."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import arc_credit as sensor, bounce_value as prior, opening_replay, arc_crossing

ROOT = Path("artifacts/cl1861_arc_credit")
STRESS = dict(**{f"skip{i}":dict(mask=i) for i in range(4)}, early=dict(shift=-33.), late=dict(shift=33.))
SIZE = dict(original=(8,6), varied=(6,4))
VISIBLE = Path("artifacts/cl1853_visible_clearance")
TRAVEL = Path("artifacts/cl1857_travel_rebound")


def paths(name, i):
    form = f"active-{i%24}.json.gz"
    if name=="original":
        a = Path("artifacts/cl1813_repeat_land")/str(i//24)
        b = VISIBLE/"camera"/str(i//24)
    else:
        a = Path("artifacts/cl1820_context_reuse/varied-reset-0")
        b = VISIBLE/"varied"
    return dict(ordinary=a/form, travel=TRAVEL/f"{name}-{i//24}"/form, cyclic=b/form)


def pins(files):
    return {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest()
            for f in sorted(set(files))}


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def write(path, files, **data):
    payload = dict(**data, cpu=process_time(), pins=pins(files))
    raw = json.dumps(payload, default=lambda x:x.tolist(), allow_nan=False, separators=(",",":"))
    with path.open("xb") as out:
        out.write(gzip.compress(raw.encode(), mtime=0))


def evidence(detections, readings, **kwargs):
    public = sensor.episode(detections, readings, **kwargs)
    n, reason = zip(*(sensor.count(public,k) for k in sensor.CHANNELS), strict=True)
    return dict(record=public, n=dict(zip(sensor.CHANNELS,n)), reason=dict(zip(sensor.CHANNELS,reason)))


def readouts(row, stress):
    d = row["detections"]
    readings = [(t["obs"]["now"]*1000.,t["encoder"],t["stopped"]) for t in row["trace"]]
    out = evidence(d, readings)
    out["prior"] = prior.read(d)
    if stress:
        out["stress"] = {k:evidence(d, readings, **q) for k,q in STRESS.items()}
    return out


def grade(row):
    stop = next((t["obs"]["now"] for t in row["trace"] if t["stopped"]),np.inf)
    hits = row["contacts"][1:6]
    n = int(np.cumprod([c["rise"]>=.045 and c["speed"]>.05 and c["time"]<stop for c in hits]).sum())
    return dict(n=n, seed=row["seed"], contacts=hits)


def summarize(rows, key, mask=None):
    obs = [r if mask is None else r["stress"][mask] for r in rows]
    n, actual = np.asarray([r["n"][key] for r in obs]), np.asarray([r["actual"]["n"] for r in rows])
    reasons = Counter(r["reason"][key] for r in obs)
    v, rise, old, onsets = [], [], [], []
    for row, r in zip(rows,obs,strict=True):
        seg = r["record"]["segments"][1:]
        for j, c in enumerate(row["actual"]["contacts"]):
            if j<2 and row["prior"][j] is not None:
                old.append(abs(row["prior"][j]["rise_mm"]-1000.*c["rise"]))
            if j<len(seg) and seg[j] is not None:
                if j<2:
                    rise.append(abs(seg[j]["rise"]-1000.*c["rise"]))
                onsets.append(abs(seg[j]["time"]-r["record"]["lag"]-1000.*c["time"]))
                if key!="height" and seg[j][key] is not None:
                    v.append(abs(seg[j][key]-c["speed"])*1000.)
    def summary(x):
        return [len(x),np.mean(x) if x else None,np.median(x) if x else None]
    return dict(n=len(rows), sensed=n.sum(), real=actual.sum(), errors=np.sum(n!=actual),
                less=np.maximum(0,actual-n).sum(), extra=np.maximum(0,n-actual).sum(),
                mae=np.mean(abs(n-actual)), reach=(n[:,None]>=np.arange(1,6)).sum(0),
                truth=(actual[:,None]>=np.arange(1,6)).sum(0), reasons=reasons, speed=summary(v),
                rise=summary(rise), prior=summary(old), onset=summary(onsets))


def compare(pairs, key):
    a = np.asarray([y["actual"]["n"]-x["actual"]["n"] for x,y in pairs])
    b = np.asarray([y["n"][key]-x["n"][key] for x,y in pairs])
    return dict(total=len(a), changes=np.sum(a!=0), right=np.sum(a*b>0), reversed=np.sum(a*b<0),
                false=np.sum((a==0)&(b!=0)), tied=np.sum((a!=0)&(b==0)), mae=np.mean(abs(a-b)))


def main():
    files = [Path(__file__), ROOT/"PROTOCOL.md", *(Path(m.__file__) for m in
             (sensor,prior,arc_crossing,opening_replay,prior.eye))]
    groups = {}
    for name, (count,width) in SIZE.items():
        groups[name] = []
        for i in range(count*width):
            d = {}
            for role,path in paths(name,i).items():
                if role!="ordinary" and not path.exists():
                    continue
                row, = read(path)
                files.append(path)
                obs = readouts(row, role=="ordinary")
                obs["actual"] = grade(row)
                assert obs["actual"]["seed"]==(181301 if name=="original" else 182001)+i
                d[role] = obs
            groups[name].append(d)
    rows = sum(groups.values(), [])
    baseline = [r["ordinary"] for r in rows]
    pairs = {k:[(r["ordinary"],r[k]) for r in rows if k in r] for k in ("travel","cyclic")}
    assert [len(p) for p in pairs.values()]==[23,46]
    pairs["combined"] = sum(pairs.values(),[])
    scopes = {name:[r["ordinary"] for r in group] for name,group in groups.items()}
    scopes.update(ordinary=baseline, all=[v for r in rows for v in r.values()])
    summary = {s:{k:summarize(v,k) for k in sensor.CHANNELS} for s,v in scopes.items()}
    changes = {s:{k:compare(v,k) for k in sensor.CHANNELS} for s,v in pairs.items()}
    stress = {s:{k:summarize(baseline,k,s) for k in sensor.CHANNELS} for s in STRESS}
    write(ROOT/"results.json.gz", files, groups=groups, summary=summary, changes=changes, stress=stress)


if __name__=="__main__":
    main()
