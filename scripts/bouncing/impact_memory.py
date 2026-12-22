"""After-hold replay of height forecasts. Separate from all actuator decisions."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_impact import Impact, approaches, optical, pair
from scripts.continual.bounce_mount import Mounted
from .checkpoint import atomic


PRIOR = Path("artifacts/real_bouncing/body12/prior.json")


def restore(data,fit):
    if data["version"]!=1 or data["mode"]!=fit.mode:
        raise ValueError("Unknown outcome estimator")
    g,b = np.asarray(data["gram"],float),np.asarray(data["rhs"],float)
    if (g.shape!=fit.gram.shape or b.shape!=fit.rhs.shape or
            not np.isfinite(g).all() or not np.isfinite(b).all() or
            not np.allclose(g,g.T) or np.linalg.eigvalsh(g).min()<=0 or
            type(data["count"]) is not int or data["count"]<0):
        raise ValueError("Invalid outcome history")
    fit.gram,fit.rhs,fit.count = g,b,data["count"]
    return fit


def decode(data):
    return restore(data,Impact("feedback"))


def encode(fit):
    return dict(version=1,mode=fit.mode,count=fit.count,
                gram=fit.gram.tolist(),rhs=fit.rhs.tolist())


def assess(data,arm,learning,baseline):
    mounted = Mounted(arm,data["roll"])
    points = approaches(data,mounted,window=.046)
    # Compute both sets of predictions before admitting any optical outcomes.
    pred = learning.forecast(points)
    fixed = baseline.forecast(points)
    seen = optical(data,mounted)
    matched = dict(pair(points,seen))
    rows = []
    for i,x in enumerate(points):
        item = dict(ack=x.issued,arrival=x.contact,adaptive_m=pred[i],frozen_m=fixed[i])
        if i in matched:
            item.update(contact=matched[i][0],observed_m=matched[i][1])
        rows.append(item)
    prior = learning.count
    learning.learn(points,seen)
    def error(values):
        if not matched:
            return None
        return round(1000*float(np.mean([abs(values[i]-event[1]) for i,event in matched.items()])),2)
    return dict(previous=prior-baseline.count,learned=learning.count-prior,
                adaptive_mae_mm=error(pred),frozen_mae_mm=error(fixed),forecasts=rows)


def remember(path,arm,checkpoint,*,comparison=False,prior=PRIOR):
    """Record the latest completed drop. Never mix demo and physical evidence."""
    return remember_fit(path,arm,checkpoint,comparison,prior,"impact",decode,assess)


def remember_fit(path,arm,checkpoint,comparison,prior,name,decoder,score):
    path,checkpoint = Path(path),Path(checkpoint)
    data = json.loads(path.read_bytes())
    if data["summary"]["demo"] is not False or data["summary"]["role"] not in ("pan","sweep"):
        raise ValueError("Expected physical PAN practice")
    seed = prior.read_bytes()
    base = decoder(json.loads(seed))
    identity = sha256(seed).hexdigest()
    key = int(path.stem)
    if comparison:
        checkpoint = checkpoint.parent/"comparison"/name/path.name
    learning = deepcopy(base)
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_bytes())
        if saved["prior"]!=identity:
            raise ValueError("Outcome prior changed")
        if key==saved["drop"]:
            return saved["last"]
        if key<saved["drop"]:
            raise ValueError("Out of order outcome history")
        learning = decoder(saved["fit"])
    report = score(data,arm,learning,base)
    payload = dict(prior=identity,drop=key,fit=encode(learning),last=report)
    with atomic(checkpoint) as output:
        output.write(json.dumps(payload,allow_nan=False).encode())
    return report
