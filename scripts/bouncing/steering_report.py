"""Measure early return forecasts without changing any verified practice action."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_steering import Center, Steering
from .center_score import examples
from .practice import CL694, replay


class Forecast:
    def __init__(self,prior):
        self.fixed = Center(prior,"fixed")
        self.online = Center(prior)
        self.points = {}
        self.labels = []

    def choose(self,turn):
        def forecast(model):
            return turn.offset+.02*(model.fit()[:-1,2]@turn.features())
        self.points[turn.start] = dict(online=forecast(self.online),fixed=forecast(self.fixed),
                                       location=turn.offset.copy())
        return np.zeros(2)

    def learn(self,record):
        point = self.points[record["start"]]
        actual = point["location"]+.02*np.array(record["y"][2])
        self.labels.append(dict(
            lead_ms=round(1000*(record["contact"]-record["start"]),2),
            radius_mm=round(float(np.linalg.norm(actual))*1000,3),
            error_mm={k:round(float(np.linalg.norm(v-actual))*1000,3) for k,v in point.items()},
            opposite={k:bool(v@actual<0) for k,v in point.items()}))
        self.online.learn(record)

    def summary(self):
        result = dict(turns=len(self.points),matched=len(self.labels))
        if self.labels:
            for name in ("online","fixed","location"):
                result[name] = dict(
                    mean_error_mm=round(float(np.mean([x["error_mm"][name] for x in self.labels])),3),
                    opposite=sum(x["opposite"][name] for x in self.labels))
            result["median_predicted_lead_ms"] = float(np.median([x["lead_ms"] for x in self.labels]))
        return result


def audit(model,path):
    data = json.loads(Path(path).read_bytes())
    if data["version"]!=2 or data["summary"]["role"] not in ("pan","sweep"):
        raise ValueError("Expected a PAN or SWEEP practice record")
    rows = {r["sampled"]:r for r in data["exchanges"]}
    monitor = Forecast(examples())
    steering = previous = None
    seen = 0

    def observe(trial):
        nonlocal steering,previous,seen
        start,seen = seen,len(trial.samples)
        if trial.active is None:
            return
        if steering is None:
            steering = Steering(trial.drop.player,monitor)
        if previous is not None:
            steering.commit(previous)
        t = trial.session.last
        steering.before(t,np.array(trial.last_feedback["q"]))
        for r in trial.samples[start:]:
            q = trial.views.position(r["stamp"])
            delta = None
            if r["stereo"] and r["point"] is not None and q is not None:
                delta = np.array(r["point"])-trial.drop.player.arm.pose(q)[0,:3]
            steering.capture(r["stamp"],delta)
        previous = rows.get(t)

    verified = replay(model,path,audit=observe)
    return dict(role=verified["role"],demo=verified["demo"],exchanges=verified["verified"],
                **monitor.summary())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records",nargs="+",type=Path)
    args = parser.parse_args()
    model = CL694()
    for path in args.records:
        print(json.dumps(audit(model,path),allow_nan=False))
