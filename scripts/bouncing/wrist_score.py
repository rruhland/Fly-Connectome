"""Vision 04. Moving wrist and fixed camera study. No device access."""
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_body import UNIT
from scripts.continual.bounce_survey import Lens, blade
from scripts.continual.bounce_wrist import attach, estimate, fit_wrist
from .learner import CL694
from .control_score import build, play, PANELS

ROOT = Path("artifacts/real_bouncing/vision04")


def sight(detector, frame):
    x = detector(frame)
    if x is None or x.clipped or x.area<12:
        return None
    return x


def point(x):
    return None if x is None else np.array([*x.center,x.radius])


def encoder(world):
    return np.rint(world.arena.joints[:5]/UNIT)*UNIT


def probe(world,arm,detector):
    rng = np.random.default_rng(309)
    xyz, uv, rows = [], [], []
    for i in range(32):
        world.reset(30900+i)
        action = rng.uniform(-1,1,5)*.32
        for t in range(12):
            if t%2 or t in (4,8):
                q = encoder(world)
                frames = world.rgb()
                if t in (4,8,11):
                    center = blade(frames["left"])
                    if center is not None:
                        pose = arm.pose(q)[0]
                        xyz.append(pose[:3]+.006*pose[3:])
                        uv.append(center)
                a,b = [point(sight(detector,frames[k])) for k in ("left","wrist")]
                if a is not None and b is not None:
                    rows.append((q,a,b))
            if world.step(np.r_[action,0.]):
                break
    fixed = Lens.fit(xyz,uv,frames["left"].shape)
    moving = fit_wrist(arm,fixed,rows,frames["wrist"].shape)
    return fixed,moving,dict(blade=len(xyz),pairs=len(rows),focal=[fixed.focal,moving.focal])


def grade(world, study, detector, sense, seeds):
    errors = {k:[] for k in ("table","hand","fused")}
    counts = {k:0 for k in ("samples","reference","clipped","missing",*errors)}
    for seed in seeds:
        world.reset(seed)
        rng = np.random.default_rng(seed)
        for t in range(32):
            if t%2:
                frames = world.rgb()
                detections = [detector(frames[k]) for k in ("left","wrist")]
                counts["samples"] += 1
                counts["clipped"] += int(any(x is not None and x.clipped for x in detections))
                counts["missing"] += int(any(x is None for x in detections))
                left, hand = [sight(detector,frames[k]) for k in ("left","wrist")]
                ref = study.hybrid(world._lenses["left"],world._wrist.at(world.arena.joints),left,hand)
                counts["reference"] += int(ref is not None)
                for key,x in sense(frames).items():
                    if x is not None:
                        counts[key] += 1
                        if ref is not None:
                            errors[key].append(np.linalg.norm(x-ref))
            if world.step(np.r_[rng.uniform(-.05,.05,5),0.]):
                break
    return dict(counts=counts,metrics={k:dict(n=len(v),mm=(1000*np.percentile(v,[50,90])).tolist()
                if v else None) for k,v in errors.items()})


def run(panel):
    model = CL694()
    from scripts.experimental import tt1061_wrist_bounce as study
    from scripts.experimental.tt29_vision import ball_pixels
    seed, cfg = PANELS[panel]
    seeds = range(seed,seed+4)
    with closing(study.WristWorld(physics=cfg)) as world:
        actor,_ = build(model,encoder(world),"reset")
        arm = actor.motor.__self__.player.arm
        fixed,moving,probes = probe(world,arm,ball_pixels)

        def sense(frames):
            a,b = [point(sight(ball_pixels,frames[k])) for k in ("left","wrist")]
            return estimate(fixed,attach(moving,arm,encoder(world)),a,b)

        comparison = grade(world,study,ball_pixels,sense,seeds)
        print(probes,comparison,flush=True)
        rows = []
        for i in seeds:
            for mode in ("table","fused"):
                counts = [0,0]
                def sensor(frames, _):
                    pos = sense(frames)[mode]
                    counts[0] += int(pos is not None)
                    counts[1] += 1
                    return pos
                result,_ = play(world,model,i,"goal",sensor)
                rows.append(dict(seed=i,mode=mode,coverage=counts,**result))
                print(i,mode,counts,result["score"],result["end"],flush=True)
        data = dict(probes=probes,comparison=comparison,rows=rows)
        (ROOT/f"{panel}.json").write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    import sys
    run(sys.argv[1])
