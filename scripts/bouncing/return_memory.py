"""After-hold assessment of lateral return forecasts, independent of actuation."""
from pathlib import Path

import numpy as np

from scripts.continual.bounce_mount import Mounted
from scripts.continual.bounce_return import ReturnFit, follow
from .impact_memory import remember_fit, restore

PRIOR = Path("artifacts/real_bouncing/body13/prior.json")


def decode(data):
    return restore(data,ReturnFit())


def assess(data,arm,learning,baseline):
    previous = learning.count
    fits = dict(adaptive=learning,frozen=baseline)
    records = follow(data,Mounted(arm,data["roll"]),fits,frozen=("frozen",))
    rows = []
    for record in records:
        point = record["point"]
        row = dict(ack=point.issued,arrival=point.contact)
        for key in fits:
            row[key+"_m"] = record["predictions"][key].tolist()
        if record["label"] is not None:
            t,xy = record["label"]
            row.update(crossing=t,observed_m=xy.tolist(),learned_at=record["learned_at"])
        rows.append(row)
    def error(mode):
        values = [np.linalg.norm(np.array(r[mode+"_m"])-r["observed_m"])
                  for r in rows if "observed_m" in r]
        return round(1000*float(np.mean(values)),2) if values else None
    return dict(previous=previous-baseline.count,learned=learning.count-previous,
                adaptive_mae_mm=error("adaptive"),frozen_mae_mm=error("frozen"),forecasts=rows)


def remember(path,arm,checkpoint,*,comparison=False,prior=PRIOR):
    return remember_fit(path,arm,checkpoint,comparison,prior,"return",decode,assess)
