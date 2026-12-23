"""Replay an ordered sequence from one Ready pose, isolating the opening weight.

Use each *recorded* response to update the next proposal. Hold the release,
camera context and online motor state fixed in each comparison. This is a
paired command test, not a simulation of changed feedback or contact.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_response8 import update
from .flow_audit import rounded


def opening(model,data,weight=None):
    from .practice import Replay
    trial = Replay(model,data)
    for i,row in enumerate(data["exchanges"]):
        t = trial.session.last = row["sampled"]
        q = np.asarray(row["q"][:5])
        ref = np.asarray(row["ref"][:5])
        trial.observe(2*i,q,ref)
        if t==data["active"] and weight is not None:
            trial.pitch_weight = weight
        action = trial.choose(q,ref)
        issued = np.asarray(row["issued"][:5])
        if t==data["active"]:
            target = ref+np.radians(rounded(np.degrees(action*trial.stride)))
            if trial.active!=t or weight is None and not np.allclose(issued,target):
                raise ValueError("Opening replay mismatch")
            z = trial.drop.player.arm.pose(np.array([ref,target]))[:,2]
            return round(float(z[1]-z[0])*1000,2)
        trial.acknowledge(issued)
    raise ValueError("Missing active sample")


def compare(model,files):
    weight = 0.
    results = []
    for path in files:
        data = json.loads(path.read_bytes())
        results.append(dict(id=path.stem,old=round(data["pitch"]["weight"],4),
                            weight=round(weight,4),recorded_mm=opening(model,data),
                            filtered_mm=opening(model,data,weight),
                            fixed_zero_mm=opening(model,data,0.)))
        weight = update(weight,data["exchanges"],data["active"])
    return results


if __name__=="__main__":
    from .practice import CL694
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",nargs="+",type=Path)
    print(json.dumps(compare(CL694(),parser.parse_args().logs),indent=2))
