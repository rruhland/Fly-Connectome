"""Body 02. Compare verified reference updates in the rendered experiment."""
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .control_score import PANELS, ROOT as ORIGINAL, build, panel_scores
from .learner import CL694
from scripts.continual.bounce_issued import Issued
from scripts.continual.bounce_body import UNIT

ROOT = Path("artifacts/real_bouncing/body02")


def trial(world, model, seed, mode, physics):
    world.reset(seed)
    q0 = world.arena.joints[:5].copy()
    policy,goal = build(model,q0,"goal")
    learner = Issued(goal.player,broken=mode=="broken") if mode!="reset" else None
    encoder = q0
    reference = q0.copy()
    previous = None
    queue = {}
    for t in range(360):
        q = world.arena.joints[:5].copy()
        if t%2:
            encoder = q
            p = physics.triangulate(world.rgb(),world._lenses)
            if p is not None and previous is not None:
                queue[t+3] = np.r_[p,30*(p-previous),0.]
            previous = p
        elif learner:
            learner.observe(t,UNIT*np.rint(encoder/UNIT),reference)
        action = policy.step(queue.pop(t,None),q)
        done = world.step(np.r_[action,0.])
        if t%2:
            assert not action.any()
        elif learner:
            reference = np.clip(reference+learner.stride*action,goal.player.lo,goal.player.hi)
            learner.acknowledge(reference)
        if done:
            break
    tape = world.record()
    events = [e for e in tape["events"] if e["kind"]=="bounce"]
    return dict(score=world.score,early=sum(e["time"]<=1.5 for e in events),
                ticks=world.ticks,end=world.reason or "censored",expired=policy.stop,
                rises=[e["rise"] for e in events], updates=goal.player.model.n),np.array(tape["actions"])


def run(panel, model):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt29_vision import ball_pixels
    old = json.loads((ORIGINAL/f"{panel}.json").read_text())
    rows = []
    _, cfg = PANELS[panel]
    with closing(physics.BounceWorld(physics=cfg)) as world, patch.object(
            physics,"native_ball_pixels",ball_pixels):
        for source in old["rows"]:
            seed = source["seed"]
            roles = {"frozen":source["roles"]["goal_frozen"].copy()}
            roles["frozen"].pop("first_change")
            for mode in ("reset","issued","broken"):
                result,tape = trial(world,model,seed,mode,physics)
                if mode=="reset":
                    base = tape
                    assert source["roles"]["goal"]["score"]==result["score"]
                n = min(len(base),len(tape))
                changed = np.flatnonzero(np.any(abs(base[:n]-tape[:n])>1.e-9,axis=1))
                result["first_change"] = int(changed[0]) if len(changed) else None
                roles[mode] = result
            print(seed,[v["score"] for v in roles.values()],flush=True)
            rows.append(dict(seed=seed,roles=roles))
    data = dict(panel=panel,scores=panel_scores(rows),rows=rows)
    (ROOT/f"{panel}.json").write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    model = CL694()
    for panel in ("nominal","load","lag"):
        run(panel,model)
