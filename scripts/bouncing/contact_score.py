"""Vision 09. Compare optical rises with independent evaluator events."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_contact import candidates, minima
from scripts.continual.bounce_mount import Mounted
from .attempt_score import PANELS, CL694, build, encoder, move_cameras, play, register


ROOT = Path("artifacts/real_bouncing/vision09")
SEEDS = dict(dev=473,nominal=12901,load=13001,lag=13101)


class Shifted:
    def __init__(self,arm):
        self.arm = arm

    def pose(self,q):
        pose = self.arm.pose(q).copy()
        pose[:,0] += .2
        return pose


def match(estimates,events):
    # A half second of stationary camera history precedes simulation time 0.
    contacts = {e["index"]:e["time"]+.5 for e in events if e["kind"]=="contact"}
    truth = {contacts[e["index"]]:e["rise"] for e in events if e["kind"]=="bounce"}
    ms,mm = [],[]
    for t,h in estimates:
        if truth:
            nearest = min(truth,key=lambda s:abs(s-t))
            if abs(nearest-t) <= .065:
                ms.append(round(abs(nearest-t)*1000,2))
                mm.append(round(abs(truth.pop(nearest)-h)*1000,2))
    return dict(count=len(estimates),matched=len(ms),time_error_ms=ms,rise_error_mm=mm)


def evaluate(trial,events):
    arm = Mounted(trial.views.arm,trial.views.roll)
    obs = trial.samples,trial.session.log
    found = candidates(*obs,arm)
    return dict(truth=sum(e["kind"]=="bounce" for e in events),
                minima=match(minima(trial.samples),events),
                optical=match([(r.stamp,r.height) for r in found],events),
                shifted=len(candidates(*obs,Shifted(arm))))


def run(panel,model):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    rows = []
    with closing(WristWorld(physics=PANELS[panel][1])) as world:
        move_cameras(physics,world)
        policy,_ = build(model,encoder(world),"reset")
        rig = register(world,policy.motor.__self__.player.arm)
        for j in range(2 if panel=="dev" else 4):
            seed = SEEDS[panel]+j
            skew = (0,1)[j%2] if panel=="dev" else (1,-1)[j%2]
            for role in ("hold","reset","frozen","compete","cold"):
                trials = []
                result = play(world,model,rig,seed,role,skew,audit=trials.append)
                row = evaluate(trials[0],world.record()["events"])
                assert result["score"] == row["truth"]
                print(seed,role,row["truth"],row["optical"]["matched"],
                      row["optical"]["count"],row["shifted"],flush=True)
                rows.append(dict(seed=seed,role=role,skew=skew,end=result["end"],**row))
    (ROOT/f"{panel}.json").write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())
    return rows


def report(rows):
    print("drops",len(rows),"truth",sum(r["truth"] for r in rows),
          "shifted",sum(r["shifted"] for r in rows))
    for name in ("minima","optical"):
        out = [r[name] for r in rows]
        print(name,"count",sum(r["count"] for r in out),
              "matched",sum(r["matched"] for r in out),
              "exact counts",sum(r[name]["count"]==r["truth"] for r in rows))
        for key in ("time_error_ms","rise_error_mm"):
            errors = [e for r in out for e in r[key]]
            if errors:
                print(key,"median/p95",np.percentile(errors,[50,95]).round(2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=SEEDS)
    args = parser.parse_args()
    model = CL694()
    report([r for panel in args.panels for r in run(panel,model)])
