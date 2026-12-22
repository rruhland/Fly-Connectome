"""Control 01. Rendered stereo closed loop, with simulator imports confined here."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.continual.bounce_body import UNIT
from scripts.continual.bounce_goal import Goal
from .learner import CL694

ROOT = Path("artifacts/real_bouncing/control01")
PANELS = {
    "dev": (435, {}),
    "nominal": (7201, {}),
    "load": (7301, dict(paddle_mass=1.2,gain=.93,damping=1.12,delay_steps=3)),
    "lag": (7401, dict(armature=1.25,stiffness=.8,friction=.9,delay_steps=4)),
}
DEV = ("reset","height","direction","goal")
TEST = ("reset","frozen","cold","goal","goal_frozen","direction")


def build(model, q, role):
    survey = dict(q=np.rint(q/UNIT)*UNIT, visible=None)
    base = "cold" if role=="cold" else "frozen" if "frozen" in role else "reset"
    step = model.trial.build(model.bank,survey,base,model.trial.audit.grader.study.build,
                             model.base,model.factor)
    player = step.__self__.player
    goal = None
    if role not in ("reset","cold","frozen"):
        goal = Goal(player,height=role!="direction",direction=role!="height")
    return model.wrapper(step), goal


def play(world, model, seed, role, sensor):
    world.reset(seed)
    # Same public q channel as BounceWorld.observe. Capture RGB only at 30 Hz.
    policy, goal = build(model, world.arena.joints[:5], role)
    previous = None
    queue = {}
    for t in range(360):
        if t%2:
            pos = sensor(world.rgb(),world._lenses)
            if pos is not None and previous is not None:
                queue[t+3] = np.r_[pos,30*(pos-previous),0.]
            previous = pos
        q = world.arena.joints[:5].copy()
        u = policy.step(queue.pop(t,None),q)
        if world.step(np.r_[u,0.]):
            break
    tape = world.record()
    events = [e for e in tape["events"] if e["kind"]=="bounce"]
    rises = [e["rise"] for e in events]
    assert len(rises)==world.score
    return dict(score=world.score, early=sum(e["time"]<=1.5 for e in events),
                ticks=world.ticks, end=world.reason or "censored", expired=policy.stop,
                rises=rises, updates=goal.updates if goal else []), np.array(tape["actions"])


def panel_scores(rows):
    result = {}
    for role in rows[0]["roles"]:
        trials = [r["roles"][role] for r in rows]
        delta = [a["score"]-r["roles"]["reset"]["score"] for a,r in zip(trials,rows)]
        errors = [abs(x-.16) for a in trials for x in a["rises"]]
        result[role] = dict(total=sum(a["score"] for a in trials),
            early=sum(a["early"] for a in trials),delta=delta,
            height_mae_mm=1000*float(np.mean(errors)) if errors else None,
            censored=sum(a["end"]=="censored" for a in trials))
    return result


def run(panel, model):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt29_vision import ball_pixels
    seed, cfg = PANELS[panel]
    rows = []
    with closing(physics.BounceWorld(physics=cfg)) as world, patch.object(
            physics,"native_ball_pixels",ball_pixels):
        for i in range(seed,seed+4):
            roles = {}
            for role in (DEV if panel=="dev" else TEST):
                result, tape = play(world,model,i,role,physics.triangulate)
                if role=="reset":
                    base = tape
                n = min(len(base),len(tape))
                changed = np.flatnonzero(np.any(abs(base[:n]-tape[:n])>1.e-9,axis=1))
                result["first_change"] = int(changed[0]) if len(changed) else None
                roles[role] = result
            print(i,{k:v["score"] for k,v in roles.items()},flush=True)
            rows.append(dict(seed=i,roles=roles))
    scores = panel_scores(rows)
    data = dict(panel=panel,physics=cfg,scores=scores,rows=rows)
    (ROOT/f"{panel}.json").write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    print(scores,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    args = parser.parse_args()
    model = CL694()
    for name in args.panels:
        run(name, model)
