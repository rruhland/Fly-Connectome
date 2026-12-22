"""Control 06. Does learning a new tool improve direct joint actions?"""
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_goal import Goal
from scripts.continual.bounce_mount import Mounted, infer
from scripts.continual.bounce_wrist import tool
from .control_score import build, panel_scores
from .learner import CL694
from .mount_score import apparatus, collect
from .rig_score import play
from .wrist_score import encoder

ROOT = Path("artifacts/real_bouncing/control06")
ROLES = ("reset","unchanged","corrected","wrong","level","online","cold")


def correction(role, arm, q, estimated):
    if role in ("reset","unchanged"):
        return 0.
    if role == "level":
        _, frame = tool(arm,q)
        return float(np.rad2deg(np.arctan2(-frame[2,0],frame[2,2])))
    if abs(estimated) <= 10:
        return 0.
    return -estimated if role == "wrong" else estimated


def make_player(model, q, role, estimated):
    base = {"reset":"reset","cold":"cold","online":"goal"}.get(role,"goal_frozen")
    policy, goal = build(model,q,base)
    player = policy.motor.__self__.player
    if role == "cold":
        goal = Goal(player)
    adjustment = correction(role,player.arm,q,estimated)
    if adjustment:
        player.arm = Mounted(player.arm,adjustment)
    return policy, goal


def run(model, panel, angle, seed):
    with apparatus(angle,True) as world:
        actor,_ = build(model,encoder(world),"reset")
        arm = actor.motor.__self__.player.arm
        data, marks = collect(world,seed//100+1200)
        rig = data.refine(arm,data.fit(arm))
        estimated = infer(rig.fixed,arm,marks).degrees
        def make(model,q,role):
            return make_player(model,q,role,estimated)
        rows = []
        for i in range(seed,seed+4):
            entries,tapes = {},{}
            for role in ROLES:
                entries[role],tapes[role] = play(world,model,i,arm,rig,role,make)
            for role, tape in tapes.items():
                n = min(len(tape),len(tapes["corrected"]))
                changed = np.flatnonzero(np.any(abs(tape[:n]-tapes["corrected"][:n]) > 1.e-9,axis=1))
                entries[role]["first_change_from_corrected"] = int(changed[0]) if len(changed) else None
            print(panel,i,round(estimated,2),{k:v["score"] for k,v in entries.items()},flush=True)
            rows.append(dict(seed=i,roles=entries))
        result = dict(angle=angle,estimate=estimated,rows=rows,scores=panel_scores(rows))
        (ROOT/f"{panel}.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    model = CL694()
    for name, angle, seed in (("standard",0,10101),("negative",-40,10201),("positive",40,10301)):
        run(model,name,angle,seed)
