"""CL1858 challenger scores, calibrated travel warnings and recorded Desk audit."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import movement_horizon_monitor as monitor
from . import movement_horizon_challenge as audit
from .movement_horizon_challenge import ROOT, source, score


def signals(rows, key):
    # Monitor index 1 and actuator index 2 denote the new controller.
    estimated = np.stack([r["monitor"][1][r["cut"]-1] for r in rows]).max(2)
    observed = np.array([abs(np.diff(np.asarray(r[key])[r["cut"]:, 2], axis=0)).sum(0).max()
                         for r in rows])
    return estimated, observed


def calibration(pilot):
    estimate, observed = signals(pilot, "q")
    return np.sort(observed[:, None]-estimate, axis=0)[int(np.ceil(.9*len(pilot)))-1]


def warnings(rows, margin):
    estimate, observed = signals(rows, "actual")
    event = observed[:, None] > 15.
    flag = estimate + margin > 15.
    return dict(n=len(rows), positives=int(event.sum()), missed=(event & ~flag).sum(0),
                false=(~event & flag).sum(0), recall=flag[event[:, 0]].mean(0),
                false_rate=flag[~event[:, 0]].mean(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"challenge.json.gz")
    parser.add_argument("--output", type=Path, default=ROOT/"audit.json")
    args = parser.parse_args()
    audit.verify()
    data = source.read(args.source)
    assert data["sources"] == source.digest(audit.PINS)
    rows = data["rows"]
    margin = calibration(source.read(ROOT/"pilot.json.gz")["rows"])
    alert = {"margin": margin}
    for k, values in (("test", source.read(ROOT/"test.json.gz")["rows"]), ("challenge", rows)):
        alert[k] = dict(plain=warnings(values, 0.), calibrated=warnings(values, margin))
    stats = score.summarize(rows)
    desk = monitor.desk(source.read(source.PREVIOUS))
    print("roles", data["roles"])
    for k in ("full", "early"):
        print(k, np.round(stats["stats"]["all"][k], 3))
    for k in ("travel", "speed", "jerk"):
        print(k, np.round(stats["stats"]["all"]["measured"][k], 3))
    print("monitor", stats["monitor"]["full"]["actual"])
    print("warning", alert)
    print("desk", desk["stats"])
    result = dict(roles=data["roles"], digest=source.digest(args.source), **stats, warnings=alert, desk=desk)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False, default=lambda v: v.tolist(), separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
