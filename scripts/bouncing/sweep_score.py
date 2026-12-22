"""Vision 13. Render continuous rotations during play and subsequent ball drops."""
import argparse
from contextlib import closing,contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.continual.bounce_sweep import Sweep
from .checkpoint import Checkpoints, identity
from .encounter import Encounter
from .pan_score import PANELS, TURN, bench

ROOT = Path("artifacts/real_bouncing/vision13")
SEEDS = dict(dev=473,nominal=16601,load=16701,mixed=16801)
ROLES = dict(pan="pan",sweep="pan",next="pan",frozen="pan_frozen",cold="pan_cold",cl694="reset")
REPEAT = dict(nominal=16901,load=17001,mixed=17101)


@contextmanager
def rotate(world,physics,degrees,duration,kind):
    camera = world.arena.model.camera(physics.CAMERAS["left"][0])
    original = camera.quat.copy()
    start = Rotation.from_quat(np.roll(original,-1))
    capture = bench.capture
    def moved(scene,phase):
        u = np.clip((scene.ticks-TURN)/(60*duration),0.,1.)
        fraction = {"next":1.,"step":float(scene.ticks>=TURN),"still":0.,
                    "sweep":u*u*(3-2*u)}[kind]
        if fraction:
            orientation = start*Rotation.from_euler("xy",np.array(degrees)*fraction,degrees=True)
            camera.quat[:] = np.roll(orientation.as_quat(),1)
        return capture(scene,phase)
    try:
        with patch.object(bench,"capture",moved):
            yield
    finally:
        camera.quat[:] = original


def run(panel,model,*,root=ROOT,seeds=SEEDS,tracker=Sweep,roles=ROLES,movement=rotate,repeat=False):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    rows = []
    if repeat:
        seeds,root = REPEAT,root/"repeat"
        roles = dict(roles,sweep="sweep",next="sweep",fresh="sweep")
    with closing(WristWorld(physics=PANELS[panel][1])) as world, TemporaryDirectory() as temp:
        bench.move_cameras(physics,world)
        policy,_ = bench.build(model,bench.encoder(world),"reset")
        rig = bench.register(world,policy.motor.__self__.player.arm)
        key = identity("sim",Encounter(model,bench.encoder(world),"sweep").learner) if repeat else None
        print(panel,rig.status(),flush=True)
        for j in range(4):
            seed = seeds[panel]+j
            degrees = ((3,7),(-2,-6),(1,-9),(-3,8))[j]
            duration = (.30,.60,1.,.45)[j]
            skew = (1,-1)[j%2]
            results,actions = {},{}
            memory = None
            modes = dict(roles)
            if panel=="dev":
                modes.update(still_pan="pan",still_sweep="pan",step_pan="pan",step_sweep="pan")
            for name,role in modes.items():
                kind = name.split("_")[0] if "_" in name else "next" if name in ("next","fresh") else "sweep"
                def factory(*args):
                    trial = bench.Attempt(*args,memory=memory if name=="next" else None)
                    if role!="sweep" and name not in ("pan","cl694","still_pan","step_pan"):
                        trial.pan = tracker(trial.views.fit.fixed)
                    return trial
                trials = []
                with movement(world,physics,degrees,duration,kind):
                    out = bench.play(world,model,rig,seed+(10000 if kind=="next" else 0),
                                     role,skew,audit=trials.append,factory=factory)
                trial = trials[0]
                if name=="sweep":
                    memory = trial.drop.learner.export()
                    if repeat:
                        path = Path(temp)/f"{seed}.npz"
                        with Checkpoints(path,key) as store:
                            store.update(trial.drop.learner,0.,final=True)
                        saved = Checkpoints(path,key).memory
                        for k,v in vars(memory).items():
                            np.testing.assert_array_equal(v,getattr(saved,k))
                        memory = saved
                if name=="next":
                    out["initial_updates"] = memory.updates
                commands = np.array([r["issued"][:5] for r in trial.session.log])
                actions[name] = commands
                pan = trial.pan
                events = world.record()["events"]
                hits = {e["index"]:e["time"] for e in events if e["kind"]=="contact"}
                rises = [hits[e["index"]] for e in events if e["kind"]=="bounce"]
                out["after"] = sum(t>=TURN/60+duration for t in rises)
                out["stereo"] = sum(r["stereo"] for r in trial.samples)
                out["corrections"] = len(pan.updates) if pan else 0
                out["following"] = getattr(pan,"followed",0)
                if name=="sweep":
                    n = min(len(commands),len(actions["pan"]))
                    changed = np.flatnonzero((commands[:n]!=actions["pan"][:n]).any(axis=1))
                    out["first_change"] = int(changed[0]) if len(changed) else None
                if name in ("still_sweep","step_sweep"):
                    out["identical"] = bool(np.array_equal(commands,actions[kind+"_pan"])
                                            and out["rises"]==results[kind+"_pan"]["rises"])
                results[name] = out
            print(seed,{k:(v["score"],v["after"],v["following"]) for k,v in results.items()},flush=True)
            rows.append(dict(seed=seed,skew=skew,degrees=degrees,duration=duration,roles=results))
    root.mkdir(parents=True,exist_ok=True)
    (root/f"{panel}.json").write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())
    return rows


def report(rows):
    for name in rows[0]["roles"]:
        if any(name not in r["roles"] for r in rows):
            continue
        trials = [r["roles"][name] for r in rows]
        print(name,sum(t["score"] for t in trials),sum(t["early"] for t in trials),
              sum(.12<=h<=.2 for t in trials for h in t["rises"]),
              sum(t["after"] for t in trials),sum(t["after"]>=2 for t in trials),
              sum(t["score"]>=2 for t in trials),sum(t["following"] for t in trials))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=SEEDS)
    parser.add_argument("--repeat",action="store_true")
    args = parser.parse_args()
    if args.repeat and "dev" in args.panels:
        parser.error("Replication uses held panels only")
    model = bench.CL694()
    report([r for panel in args.panels for r in run(panel,model,repeat=args.repeat)])
