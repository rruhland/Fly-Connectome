"""Causal impact forecast comparison on shared clocks. Run as a module."""
from pathlib import Path
import json

import numpy as np

from .bounce_view import View, Rebound
from .bounce_view_score import load, project, PANELS

ROOT = Path("artifacts/real_bouncing/vision02")


def errors(samples, events):
    models = [View(), Rebound(False), Rebound()]
    previous = []
    for t, p in samples:
        estimates = [model.predict(t) for model in models]
        if estimates[0] is not None:
            (t0,x0),(t1,x1) = previous[-2:]
            estimates.append(x1+(x1-x0)*(t-t1)/(t1-t0))
            yield (any(t1<c<=t for c in events),
                   np.linalg.norm(np.asarray(estimates)-p[:2], axis=1))
        for model in models:
            model.observe(t,p)
        previous.append((t,np.asarray(p[:2])))


def evaluate(panel, sampling):
    records = []
    for i in range(4):
        data = load(Path("artifacts")/panel/f"reset-{i}.json.gz")["record"]
        events = [e["time"] for e in data["tape"]["events"] if e["kind"]=="contact"]
        for camera in (0,1):
            seed = (21000 if sampling=="thin" else 20300) + 2*i+camera
            samples = list(project(data["history"],seed,camera,sampling=="missed"))
            if sampling == "thin":
                samples = [p for j,p in enumerate(samples) if j%3 != 1]
            records.extend(errors(samples,events))
    result = {}
    for crossed in (True, False):
        diffs = [e for x,e in records if x == crossed]
        result["crossing" if crossed else "between"] = dict(
            n=len(diffs), **dict(zip(("free","fixed","learned","velocity"),
                                     np.mean(diffs,axis=0).tolist())))
    return result


if __name__ == "__main__":
    result = {p+"_"+s:evaluate(p,s) for p in PANELS for s in ("full","missed","thin")}
    (ROOT/"impact.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    for key,metrics in result.items():
        print(key, [[round(x,2) for x in m.values()] for m in metrics.values()])
