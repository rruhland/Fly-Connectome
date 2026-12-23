"""Replay numeric wrist flex logs against a grid of plausible delayed drives."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from .plate_score import DT


def trace(record):
    """Read wrist changes from activation, including a possible last readback."""
    active = record["active"]
    if active is None:
        return None
    rows = [r for r in record["exchanges"] if r["sampled"]>=active]
    if not rows or not all(r["wrote"] for r in rows):
        return None
    terminal = record.get("terminal_feedback")
    samples = rows.copy()
    if terminal and terminal["sampled"]>rows[-1]["sampled"]:
        samples.append(terminal)
    if len(samples)<2:
        return None
    times = np.array([r["sampled"] for r in samples])-rows[0]["sampled"]
    targets = np.degrees([r["issued"][3]-rows[0]["ref"][3] for r in rows])
    positions = np.degrees([s["q"][3]-rows[0]["q"][3] for s in samples])
    if (not np.isfinite(np.r_[times,targets,positions]).all()
            or not np.all((.016<=np.diff(times))&(np.diff(times)<=.055))):
        raise ValueError("Expected uninterrupted active readings")
    return times,targets,positions


def paths(times,targets,grid):
    """Batch the fake drive's update in degrees at the recorded command times.

    Lag is additional to the simulator's 10 ms exchange allowance.
    Each prediction starts at rest. Feedback is used only in scoring.
    """
    speed,accel,lag,slack = np.asarray(grid,float).T
    t = np.arange(int(round(times[-1]/DT)))*DT
    index = np.searchsorted(times[:len(targets)],t[:,None]-.010-.001*lag+1.e-9,side="right")
    q = np.zeros(len(grid))
    v = q.copy()
    result = [q]
    for step in np.r_[0.,targets][index]:
        delta = step-q
        distance = np.maximum(0.,abs(delta)-slack)
        desired = np.sign(delta)*np.minimum(speed,np.sqrt(2*accel*distance))
        v += np.clip(desired-v,-accel*DT,accel*DT)
        q = q+v*DT
        result.append(q)
    return np.array(result)[np.rint(times/DT).astype(int)]


def candidates(traces):
    grid = np.asarray(list(product((6.,8.,10.,10.5,11.,12.,15.,22.,35.),
                                   (80,160,250,400,600,900),
                                   range(10,116,5),(.1,.3,.5,.7,1.,1.3,1.6))))
    train = [i for i,(_,goals,_) in enumerate(traces) if min(goals)<=-4.]
    if not train:
        raise ValueError("No sustained wrist lift for fitting")
    errors = np.array([abs(paths(t,u,grid)[1:]-y[1:,None]).mean(axis=0) for t,u,y in traces])
    loss = errors[train].mean(axis=0)
    best = int(np.argmin(loss))
    # Keep every fit within roughly half an encoder count in MAE.
    good = grid[loss<=loss[best]+.044]
    return grid,train,errors,best,good


def fit(traces):
    grid,train,errors,best,good = candidates(traces)
    return dict(order=["deg_s","deg_s2","extra_lag_ms","slack_deg"],candidates=len(grid),
                training_indices=train,best=grid[best].tolist(),near_count=len(good),
                low=good.min(axis=0).tolist(),high=good.max(axis=0).tolist(),
                samples=[len(t)-1 for t,_,_ in traces],
                predicted_mae_deg=errors[:,best].round(4).tolist(),
                stationary_mae_deg=[round(float(abs(y[1:]).mean()),4) for _,_,y in traces])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    records = [trace(json.loads(p.read_bytes())) for p in sorted(args.folder.glob("*.json"))]
    print(json.dumps(fit([x for x in records if x is not None]),allow_nan=False))
