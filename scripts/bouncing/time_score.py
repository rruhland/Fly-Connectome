"""Control 02. Retiming the public image stream in a closed loop."""
from contextlib import closing
import json
from pathlib import Path
import numpy as np

from scripts.continual.bounce_time import Clock
from scripts.continual.bounce_wrist import attach, estimate
from .wrist_score import probe, encoder, point, sight
from .learner import CL694
from .control_score import build, panel_scores

ROOT = Path("artifacts/real_bouncing/control02")
MODES = dict(reset=(2,3,False),hold=(3,3,False),arc=(3,3,True),
             late_hold=(3,5,False),late_arc=(3,5,True))


def trial(world, model, seed, sensor, interval, delay, project):
    world.reset(seed)
    policy, _ = build(model,encoder(world),"goal")
    clock = Clock()
    queue = {}
    previous = None
    for t in range(360):
        if (t-1)%interval==0:
            queue[t+delay] = sensor(world.rgb(),encoder(world))
        if t in queue:
            clock.capture((t-delay)/60,queue.pop(t))
        packet = None
        if not t%2:
            current = clock.read((t-3)/60,project)
            if current is not None and previous is not None:
                packet = np.r_[current,30*(current-previous),0.]
            previous = current
        u = policy.step(packet,world.arena.joints[:5].copy())
        if world.step(np.r_[u,0.]):
            break
    tape = world.record()
    events = [e for e in tape["events"] if e["kind"]=="bounce"]
    return dict(score=world.score,early=sum(e["time"]<=1.5 for e in events),
                ticks=world.ticks,end=world.reason or "censored",expired=policy.stop,
                rises=[e["rise"] for e in events],projected=clock.projected)


def run():
    model = CL694()
    from scripts.experimental import tt1061_wrist_bounce as study
    from scripts.experimental.tt29_vision import ball_pixels
    with closing(study.WristWorld()) as world:
        actor,_ = build(model,encoder(world),"reset")
        arm = actor.motor.__self__.player.arm
        fixed,moving,probes = probe(world,arm,ball_pixels)
        def sensor(frames,q):
            a,b = [point(sight(ball_pixels,frames[k])) for k in ("left","wrist")]
            return estimate(fixed,attach(moving,arm,q),a,b)["fused"]
        rows = []
        for seed in range(7201,7205):
            roles = {name:trial(world,model,seed,sensor,*cfg) for name,cfg in MODES.items()}
            print(seed, [v["score"] for v in roles.values()],flush=True)
            rows.append(dict(seed=seed,roles=roles))
        data = dict(probes=probes,scores=panel_scores(rows),rows=rows)
        print(data["scores"])
        (ROOT/"nominal.json").write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    run()
