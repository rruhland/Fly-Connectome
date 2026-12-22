"""Control 05. Closed loop from ordinary Auto images, including registration."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_rig import Survey
from scripts.continual.bounce_survey import blade
from scripts.continual.bounce_time import Clock
from .appearance import Appearance
from .control_score import build, panel_scores, PANELS
from .learner import CL694
from .material_score import material, COLORS
from .survey_score import move_cameras
from .wrist_score import encoder, sight

ROOT = Path("artifacts/real_bouncing/control05")
SEEDS = dict(dev=456, nominal=9101, moved=9201, load=9301)


class Eyes:
    def __init__(self):
        self.detectors = [Appearance(ellipses=True) for _ in range(2)]

    def marks(self, frames):
        return tuple(det.locate(frames[name][:,:,::-1].copy())
                     for det, name in zip(self.detectors, ("left", "wrist")))


def capture(world, phase):
    name = ("orange", "green", "white", "violet")[phase % 4]
    if name == "orange":
        return world.rgb()
    return material(world, COLORS[name])


def survey(world):
    rng = np.random.default_rng(309)
    data = None
    for i in range(32):
        world.reset(30900+i)
        eyes = Eyes()
        action = rng.uniform(-1,1,5)*.32
        for t in range(12):
            if t % 3 == 1:
                frames = capture(world, i+t//3)
                if data is None:
                    data = Survey(frames["left"].shape)
                data.observe(encoder(world), blade(frames["left"]), *eyes.marks(frames))
            if world.step(np.r_[action,0.]):
                break
    return data


def grade(world, study, arm, rigs, seed):
    from scripts.experimental.tt29_vision import ball_pixels
    errors = {k: [] for k in rigs}
    total = seen = 0
    for i in range(4):
        # Separate from the closed-loop seeds. Only the evaluator sees these rays.
        world.reset(10000+seed+i)
        eyes = Eyes()
        rng = np.random.default_rng(10000+seed+i)
        for t in range(32):
            if t % 3 == 1:
                total += 1
                ref = world.rgb()
                left, wrist = [sight(ball_pixels,ref[k]) for k in ("left","wrist")]
                oracle = study.hybrid(world._lenses["left"],world._wrist.at(world.arena.joints),
                                      left,wrist)
                marks = eyes.marks(capture(world,i+t//9))
                if oracle is not None:
                    seen += 1
                    for k, rig in rigs.items():
                        point = rig.locate(arm,encoder(world),*marks)
                        if point is not None:
                            errors[k].append(1000*float(np.linalg.norm(point-oracle)))
            if world.step(np.r_[rng.uniform(-.05,.05,5),0.]):
                break
    return dict(frames=total, reference=seen,
                mm={k:dict(n=len(v), p50_p90=np.percentile(v,[50,90]).round(3).tolist() if v else None)
                    for k,v in errors.items()})


def play(world, model, seed, arm, rig, role, make=build):
    world.reset(seed)
    policy, goal = make(model, encoder(world), role if role != "hold" else "frozen")
    eyes = Eyes()
    queue, clock, previous = {}, Clock(), None
    counts = dict(both=0, table=0, wrist=0, missing=0)
    issued = []
    for t in range(360):
        if t % 3 == 1:
            pair = eyes.marks(capture(world,seed+t//30))
            a,b = pair
            mode = ("missing" if a is None and b is None else
                    "wrist" if a is None else "table" if b is None else "both")
            counts[mode] += 1
            queue[t+3] = rig.locate(arm,encoder(world),*pair)
        if t in queue:
            clock.capture((t-3)/60,queue.pop(t))
        packet = None
        if t % 2 == 0:
            position = clock.read((t-3)/60,True)
            if position is not None and previous is not None:
                packet = np.r_[position,30*(position-previous),0.]
            previous = position
        u = np.zeros(5) if role == "hold" else policy.step(packet,world.arena.joints[:5].copy())
        issued.append(u.copy())
        if world.step(np.r_[u,0.]):
            break
    events = [e for e in world.record()["events"] if e["kind"]=="bounce"]
    return dict(score=world.score, early=sum(e["time"]<=1.5 for e in events),
                ticks=world.ticks, end=world.reason or "censored", expired=policy.stop,
                rises=[e["rise"] for e in events], optical=counts,
                updates=goal.updates if goal else []), np.array(issued)


def run(panel, model, use, nominal):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental import tt1061_wrist_bounce as study
    seed = SEEDS[panel]
    config = PANELS["load"][1] if panel=="load" else {}
    with closing(study.WristWorld(physics=config)) as world:
        if panel in ("moved","load"):
            move_cameras(physics, world)
        actor,_ = build(model,encoder(world),"reset")
        arm = actor.motor.__self__.player.arm
        data = survey(world)
        first = data.fit(arm)
        rigs = dict(sequential=first, joint=data.refine(arm,first))
        fit = dict(blade=len(data.blade), pairs=len(data.pairs),
                   focal={k:[r.fixed.focal,r.wrist.focal] for k,r in rigs.items()})
        if panel in ("moved","load"):
            rigs["stale"] = nominal
        comparison = grade(world,study,arm,rigs,seed)
        print(panel,fit,comparison,flush=True)
        rows = []
        roles = (["reset","sequential","joint"] if panel=="dev" else
                 ["reset","frozen","cold","goal","goal_frozen","hold"])
        if "stale" in rigs:
            roles.append("stale")
        for i in range(seed,seed+4):
            entries, tapes = {}, {}
            for role in roles:
                rig = rigs.get(role,rigs[use])
                mode = "goal" if role in rigs else role
                entries[role],tapes[role] = play(world,model,i,arm,rig,mode)
            if "goal" in entries:
                for role, tape in tapes.items():
                    n = min(len(tape),len(tapes["goal"]))
                    changed = np.flatnonzero(np.any(abs(tape[:n]-tapes["goal"][:n])>1.e-9,axis=1))
                    entries[role]["first_change_from_goal"] = int(changed[0]) if len(changed) else None
            print(i,{k:v["score"] for k,v in entries.items()},flush=True)
            rows.append(dict(seed=i,roles=entries))
        result = dict(panel=panel,physics=config,fit=fit,grade=comparison,selected=use,
                      rows=rows,scores=panel_scores(rows))
        (ROOT/f"{panel}.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
        return rigs[use]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", choices=("sequential","joint"))
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    model = CL694()
    if args.dev:
        run("dev",model,args.fit,None)
    else:
        nominal = run("nominal",model,args.fit,None)
        for panel in ("moved","load"):
            run(panel,model,args.fit,nominal)
