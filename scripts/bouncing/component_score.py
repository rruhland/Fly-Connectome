"""Control 13. Isolate optical steering, height and within-drop inverse updates."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from .attempt_score import PANELS, Attempt, CL694, build, encoder, move_cameras, play, register
from .control_score import panel_scores

ROOT = Path("artifacts/real_bouncing/control13")
SEEDS = dict(nominal=12901,load=13001,lag=13101)
ROLES = ("reset","plain","height","direction","frozen","motor","compete")


class Components(Attempt):
    def __init__(self,session,views,model,role,start):
        motor = {"plain":"frozen","height":"frozen","direction":"frozen",
                 "motor":"compete"}.get(role,role)
        super().__init__(session,views,model,motor,start)
        if self.drop.goal:
            self.drop.goal.height = role not in ("plain","direction","motor")
            self.drop.goal.direction = role not in ("plain","height","motor")


def measure(world,model,rig,seed,skew,roles,factory):
    runs = {}
    for role in roles:
        audit = []
        row = play(world,model,rig,seed,role,skew,factory=factory,audit=audit.append)
        trial = audit[0]
        issued = np.array([r["issued"][:5] for r in trial.session.log])
        if not runs:
            base = issued
        n = min(len(issued),len(base))
        diff = np.flatnonzero(np.any(abs(issued[:n]-base[:n])>1.e-8,axis=1))
        row["change_ms"] = round(1000*(diff[0]/30-.5),2) if len(diff) else None
        row["band"] = sum(.12 <= z <= .20 for z in row["rises"])
        runs[role] = row
    print(seed,{k:v["score"] for k,v in runs.items()},flush=True)
    return dict(seed=seed,skew=skew,roles=runs)


def run(panel,model,*,seeds=SEEDS,roles=ROLES,factory=Components,root=ROOT):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    with closing(WristWorld(physics=PANELS[panel][1])) as world:
        move_cameras(physics,world)
        policy,_ = build(model,encoder(world),"reset")
        rig = register(world,policy.motor.__self__.player.arm)
        rows = [measure(world,model,rig,seeds[panel]+j,(1,-1)[j%2],roles,factory)
                for j in range(4)]
    root.mkdir(exist_ok=True,parents=True)
    out = dict(rows=rows,scores=panel_scores(rows))
    (root/f"{panel}.json").write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    return rows


def summary(rows):
    for role,s in panel_scores(rows).items():
        print(role,s["total"],s["early"],sum(r["roles"][role]["band"] for r in rows),
              round(s["height_mae_mm"],1),s["delta"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=SEEDS)
    args = parser.parse_args()
    model = CL694()
    summary([r for panel in args.panels for r in run(panel,model)])
