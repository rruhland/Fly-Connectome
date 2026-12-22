"""Control 04. Compensate only from measured command-response history."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.continual.bounce_body import UNIT
from scripts.continual.bounce_body_score import drop, table
from scripts.continual.bounce_lag import Lag, compensate, impulse
from .control_score import build, panel_scores, PANELS as BASE
from .learner import CL694

ROOT = Path("artifacts/real_bouncing/control04")
PANELS = dict(dev=(435, dict(delay_steps=16)), nominal=(8101, {}),
              delay=(8201, dict(delay_steps=16)),
              load=(8301, {**BASE["load"][1], "delay_steps": 32}))
ROLES = ("reset", "cold", "goal_frozen", "adaptive", "constant", "wrong")


def play(world, model, seed, role, sensor, kernel, revised=False):
    world.reset(seed)
    policy, goal = build(model, world.arena.joints[:5], role if role in ROLES[:2] else "goal_frozen")
    lag = Lag(kernel, wrong=role == "wrong")
    if role in ROLES[3:]:
        def lead():
            if role == "constant":
                return 2.
            return 2.*round(lag.lead/2.) if revised else lag.lead
        compensate(goal.player, lead, taper=revised)
    queue = {}
    previous = None
    estimates = []
    for t in range(360):
        if t % 2:
            pos = sensor(world.rgb(), world._lenses)
            if pos is not None and previous is not None:
                queue[t+3] = np.r_[pos, 30*(pos-previous), 0.]
            previous = pos
        q = world.arena.joints[:5].copy()
        if t % 2 == 0 and policy.stop is None:
            # Earlier delivers the preceding sample at the action tick.
            measured = q if not t else policy.reading
            estimates.append(lag.observe(np.rint(measured/UNIT)*UNIT))
        u = policy.step(queue.pop(t, None), q)
        done = world.step(np.r_[u, 0.])
        if not t % 2 and policy.stop is None:
            lag.commit(u * model.bank.stride)
        if done:
            break
    events = [e for e in world.record()["events"] if e["kind"] == "bounce"]
    return dict(score=world.score, early=sum(e["time"] <= 1.5 for e in events),
                ticks=world.ticks, end=world.reason or "censored", expired=policy.stop,
                rises=[e["rise"] for e in events], lag_ticks=np.round(estimates, 4).tolist())


def run(panel, model, kernel, revised):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt29_vision import ball_pixels
    seed, cfg = PANELS[panel]
    rows = []
    with closing(physics.BounceWorld(physics=cfg)) as world, patch.object(
            physics, "native_ball_pixels", ball_pixels):
        for i in range(seed, seed+4):
            roles = {role: play(world, model, i, role, physics.triangulate, kernel, revised)
                     for role in ROLES}
            print(i, {k: v["score"] for k, v in roles.items()}, flush=True)
            rows.append(dict(seed=i, roles=roles))
    result = dict(panel=panel, physics=cfg, scores=panel_scores(rows), rows=rows)
    name = ("revised-" if revised else "") + panel
    (ROOT/f"{name}.json").write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revised", action="store_true")
    parser.add_argument("panels", nargs="+", choices=PANELS)
    args = parser.parse_args()
    model, kernel = CL694(), impulse(table())
    if args.revised:
        kernel = impulse((drop(Path(f"artifacts/cl694_encounter_repeat/reset-{i}.json.gz"))
                          for i in (0, 1)), kernel)
    for panel in args.panels:
        run(panel, model, kernel, args.revised)
