"""Vision 12. Render actual changes to the fixed lens during closed-loop play."""
import argparse
from contextlib import closing, contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import attempt_score as bench

ROOT = Path("artifacts/real_bouncing/vision12")
PANELS = dict(dev=(473,{}),nominal=(13801,{}),load=(13901,bench.PANELS["load"][1]),
              mixed=(14001,dict(gravity=.94,mass=1.07,drag=1.18,damping=.84,
                                strength=.78,gain=.96,armature=1.16,delay_steps=2)))
ROLES = dict(stable="range",unaware="range",follow="pan",next="pan",
             frozen="pan_frozen",cold="pan_cold")
TURN = 24


@contextmanager
def change_view(world,physics,degrees,*,role="follow"):
    camera = world.arena.model.camera(physics.CAMERAS["left"][0])
    original = camera.quat.copy()
    start = Rotation.from_quat(np.roll(original,-1))
    end = start*Rotation.from_euler("xy",degrees,degrees=True)
    final = np.roll(end.as_quat(),1)
    capture = bench.capture
    def moved(scene,phase):
        if role=="next" or (role!="stable" and scene.ticks>=TURN):
            camera.quat[:] = final
        return capture(scene,phase)
    try:
        with patch.object(bench,"capture",moved):
            yield
    finally:
        camera.quat[:] = original


def run(panel,model):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    first,params = PANELS[panel]
    rows = []
    with closing(WristWorld(physics=params)) as world:
        bench.move_cameras(physics,world)
        policy,_ = bench.build(model,bench.encoder(world),"reset")
        rig = bench.register(world,policy.motor.__self__.player.arm)
        for j in range(2 if panel=="dev" else 4):
            seed = first+j
            skew = (1,-1)[j%2]
            degrees = ((3,7),(-2,-6),(1,-9),(-3,8))[j]
            results = {}
            for role,controller in ROLES.items():
                trials = []
                with change_view(world,physics,degrees,role=role):
                    out = bench.play(world,model,rig,seed,controller,skew,audit=trials.append)
                pan = trials[0].pan
                events = world.record()["events"]
                impacts = {e["index"]:e["time"] for e in events if e["kind"]=="contact"}
                out["after"] = sum(e["kind"]=="bounce" and impacts[e["index"]]>=TURN/60
                                   for e in events)
                out["turns"] = [] if pan is None else [
                    [round(1000*(t-.5)),round(pixels,2)] for t,pixels in pan.updates]
                results[role] = out
            print(seed,{r:(v["score"],v["end"],len(v["turns"])) for r,v in results.items()},flush=True)
            rows.append(dict(seed=seed,skew=skew,degrees=degrees,roles=results))
    (ROOT/f"{panel}.json").write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())
    return rows


def report(rows):
    for role in ROLES:
        trials = [r["roles"][role] for r in rows]
        print(role,sum(r["score"] for r in trials),sum(r["after"] for r in trials),
              sum(r["after"]>=2 for r in trials),
              sum(r["end"]=="Camera survey changed" for r in trials),
              sum(r["early"] for r in trials))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    args = parser.parse_args()
    model = bench.CL694()
    report([r for panel in args.panels for r in run(panel,model)])
