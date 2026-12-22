"""Control 03. Timestamp-aware delivery on the Vision 04 apparatus."""
import json
from contextlib import closing
from pathlib import Path

import numpy as np

from .control_score import build, panel_scores, PANELS
from .learner import CL694
from .wrist_score import probe, encoder, point, sight
from scripts.continual.bounce_timed import Exchange, Timed
from scripts.continual.bounce_wrist import attach, estimate

ROOT = Path("artifacts/real_bouncing/control03")


def trial(world, model, seed, sensor, delay):
    world.reset(seed)
    policy,goal = build(model,encoder(world),"goal")
    policy = Exchange(policy.motor)
    goal.player.flight = flight = Timed()
    queue = {}
    pending = None
    for t in range(360):
        if t%3==1:
            queue[t+delay] = (t/60,sensor(world.rgb(),encoder(world)))
        if t in queue:
            pending = queue.pop(t)
        packet = None
        if not t%2 and pending is not None:
            flight.stamp,current = pending
            if current is not None:
                packet = np.r_[current,np.zeros(4)]
            pending = None
        u = policy.step(packet,world.arena.joints[:5].copy(),flight.stamp)
        if world.step(np.r_[u,0.]):
            break
    events = [e for e in world.record()["events"] if e["kind"]=="bounce"]
    return dict(score=world.score,early=sum(e["time"]<=1.5 for e in events),
                ticks=world.ticks,end=world.reason or "censored",expired=policy.stop,
                rises=[e["rise"] for e in events],received=flight.count,gravity=flight.gravity)


def run(panel):
    model = CL694()
    from scripts.experimental import tt1061_wrist_bounce as study
    from scripts.experimental.tt29_vision import ball_pixels
    from .time_score import trial as arc
    seed, cfg = PANELS[panel]
    with closing(study.WristWorld(physics=cfg)) as world:
        actor,_ = build(model,encoder(world),"reset")
        arm = actor.motor.__self__.player.arm
        fixed,moving,probes = probe(world,arm,ball_pixels)
        def sensor(frames,q):
            a,b = [point(sight(ball_pixels,frames[k])) for k in ("left","wrist")]
            return estimate(fixed,attach(moving,arm,q),a,b)["fused"]
        rows = []
        for i in range(seed,seed+4):
            if panel=="nominal":
                prior = json.loads((ROOT.parent/"control02/nominal.json").read_text())
                base = next(r["roles"] for r in prior["rows"] if r["seed"]==i)
                roles = {k:base[k] for k in ("reset","arc","late_arc")}
            else:
                roles = dict(reset=arc(world,model,i,sensor,2,3,False),
                             arc=arc(world,model,i,sensor,3,3,True),
                             late_arc=arc(world,model,i,sensor,3,5,True))
            roles["timed"] = trial(world,model,i,sensor,3)
            roles["late_timed"] = trial(world,model,i,sensor,5)
            print(i,[(v["score"],v["expired"]) for v in roles.values()],flush=True)
            rows.append(dict(seed=i,roles=roles))
        data = dict(probes=probes,scores=panel_scores(rows),rows=rows)
        print(data["scores"])
        (ROOT/f"{panel}.json").write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    import sys
    run(sys.argv[1])
