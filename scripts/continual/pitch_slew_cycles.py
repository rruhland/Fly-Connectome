"""CL1827. Post hoc check of jerk on equal-duration complete measured cycles."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from . import pitch_slew_analysis as report

ROOT = report.ROOT


def windows(x):
    """Return position endpoints, inclusive. Start at the midpoint reversal interval's right read."""
    velocity = np.diff(np.asarray(x)[:, 1:4].mean(axis=1))*30
    indices = np.flatnonzero(abs(velocity) > report.audit.motion_quality.THRESHOLD)
    turns = indices[1:][np.diff(np.sign(velocity[indices])) != 0]+1
    endpoints = turns[::2].tolist()
    return list(zip(endpoints, endpoints[1:]))


def compare(diag):
    records = diag["motion"]["matched"]["measured"]["roles"]
    files = {ROOT/"diagnostics.json", Path(__file__), Path(report.__file__)}
    out = []
    for i, row in enumerate(diag["roster"]):
        if row["switch"] is None:
            continue
        path = ROOT/f"check-{i}.json.gz"
        files.add(path)
        slots = report.audit.load(path)["row"]["slots"]
        stop = min(s["stop"] for s in slots.values())
        start = slots["phase"]["onset"]-1+row["switch"]
        pairs = {}
        for k in ("phase", "shared"):
            f = ROOT/f"{k}-{i}.json.gz"
            files.add(f)
            item, = report.audit.load(f)
            q = np.array([t["measured"] for t in item["trace"][16:]])[start:stop+1]
            spans = windows(q)
            ref = records[k]["records"][i]
            assert item["seed"] == ref["seed"] == row["seed"]
            assert [b-a for a,b in spans] == ref["periods"]
            pairs[k] = []
            for a,b in spans:
                t = np.arange(b-a+1)/30
                metrics = report.audit.motion_quality.score(t, q[a:b+1], report.audit.motion_quality.AXES)["arm"]
                pairs[k].append(dict(start=a+start, length=b-a,
                                     **{name:metrics[name] for name in ("speed", "jerk", "jerk_per_speed")}))
        for n,(x,y) in enumerate(zip(pairs["phase"], pairs["shared"]), 1):
            out.append(dict(seed=row["seed"], cycle=n, same=x["length"]==y["length"], phase=x, shared=y))
    same = [r for r in out if r["same"]]
    summary = {metric:dict(lower=sum(r["shared"][metric] < r["phase"][metric] for r in same),
                           mean=[np.mean([r[k][metric] for r in same]) for k in ("phase","shared")])
               for metric in ("speed", "jerk", "jerk_per_speed")}
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    return dict(pins=pins, common=len(out), equal=len(same), offers=len({r["seed"] for r in same}),
                comparisons=out, equal_summary=summary)


if __name__ == "__main__":
    result = compare(json.loads((ROOT/"diagnostics.json").read_bytes()))
    print(result["common"], result["equal"], result["offers"], result["equal_summary"])
    with (ROOT/"cycles.json").open("x") as target:
        json.dump(dict(result, cpu=time.process_time()), target, allow_nan=False, indent=2)
        target.write("\n")
