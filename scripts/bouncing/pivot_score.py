"""Vision 14. Table camera rolling and translating around an offset mount."""
import argparse
from contextlib import closing, contextmanager, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.continual.bounce_pivot import Pivot
from scripts.continual.bounce_wrist import attach, estimate
from .checkpoint import Checkpoints, identity
from .encounter import Encounter
from .pan_score import PANELS, TURN, bench

ROOT = Path("artifacts/real_bouncing/vision14")
SEEDS = dict(dev=473,nominal=18401,load=18501,mixed=18601)
REPEAT = dict(nominal=18701,load=18801,mixed=18901)
ROLES = dict(pan="pan",sweep="sweep",pivot="pan",frozen="pan_frozen",cold="pan_cold",
             cl694="reset",next="pan",fresh="pan",next_sweep="sweep",series="pan")
LEVER = np.array([.08,-.10,.15])


@contextmanager
def rotate(world,physics,degrees,duration,kind):
    camera = world.arena.model.camera(physics.CAMERAS["left"][0])
    pos,quat = camera.pos.copy(),camera.quat.copy()
    start = Rotation.from_quat(np.roll(quat,-1))
    capture = bench.capture
    truth = {}
    def moved(scene,phase):
        u = np.clip((scene.ticks-TURN)/(60*duration),0.,1.)
        fraction = dict(next=1.,still=0.,turn=u*u*(3-2*u),pure=u*u*(3-2*u))[kind]
        if fraction:
            angles = (*degrees[:2],0.) if kind=="pure" else degrees
            orientation = start*Rotation.from_euler("xyz",np.array(angles)*fraction,degrees=True)
            camera.quat[:] = np.roll(orientation.as_quat(),1)
            if kind!="pure":
                camera.pos[:] = pos+start.apply(LEVER)-orientation.apply(LEVER)
        truth[scene.ticks] = scene.arena.ball.copy()
        return capture(scene,phase)
    try:
        with patch.object(bench,"capture",moved):
            yield truth
    finally:
        camera.quat[:] = quat
        camera.pos[:] = pos


class Adapter:
    """Keep both geometric estimates on the exact same public images."""
    def __init__(self,views,apply):
        self.views,self.apply = views,apply
        self.pivot = Pivot(views.fit.fixed)
        self.rows = []

    @property
    def current(self):
        return self.pivot.current if self.apply else self.pivot.follow.current

    def observe(self,t,pose,mark):
        q = self.views.position(t)
        wrist = attach(self.views.fit.wrist,self.views.arm,q)
        corrected = self.pivot.observe(t,pose,mark,wrist,self.pair)
        if corrected is None:
            return None
        if all(x is not None for x in self.pair):
            raw = self.pivot.follow.current
            points = [estimate(l,wrist,*self.pair)["fused"] for l in (raw,corrected)]
            self.rows.append((round(t*60)-30,points))
        return self.current


class Trial(bench.Attempt):
    store = None

    def cycle(self,data,deadline):
        row = super().cycle(data,deadline)
        if self.store is not None and self.active is not None:
            self.store.update(self.drop.learner,row["ack"])
        return row

    def reconstruct(self,t,blade,pair):
        if isinstance(self.pan,Adapter):
            self.pan.pair = pair
        return super().reconstruct(t,blade,pair)


def grade(adapter,truth,begin):
    rows = [(tick,points) for tick,points in adapter.rows if tick>=begin]
    errors = [[1000*np.linalg.norm(point-truth[tick]) for point in points]
              for tick,points in rows if all(p is not None for p in points)]
    return dict(pairs=len(rows),matched=len(errors),fits=adapter.pivot.fits,
                degrees=round(float(np.rad2deg(adapter.pivot.angle)),2),
                mean_mm=np.mean(errors,axis=0).round(3).tolist() if errors else None)


def run(panel,model,*,root=ROOT,repeat=False):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    rows = []
    if repeat:
        root = root/"repeat"
    with closing(WristWorld(physics=PANELS[panel][1])) as world, TemporaryDirectory() as temp:
        bench.move_cameras(physics,world)
        policy,_ = bench.build(model,bench.encoder(world),"reset")
        rig = bench.register(world,policy.motor.__self__.player.arm)
        key = identity("sim",Encounter(model,bench.encoder(world),"pan").learner)
        print(panel,rig.status(),flush=True)
        for j,degrees in enumerate(((3,7,6),(-2,-6,8),(1,-9,-6),(-3,8,-8))):
            seed = (REPEAT if repeat else SEEDS)[panel]+j
            duration = (.30,.60,1.,.45)[j]
            skew = (1,-1)[j%2]
            roles = dict(ROLES)
            if repeat:
                roles = dict(sweep="sweep",pivot="pan",frozen="pan_frozen",cold="pan_cold",
                             series="pan",continuous="sweep",default="pan")
            if panel=="dev":
                del roles["series"]
                roles.update(still_sweep="sweep",still_pivot="pan",pure_sweep="sweep",pure_pivot="pan")
            results,actions = {},{}
            memory = None
            for name,role in roles.items():
                kind = name.split("_")[0] if "_" in name else "next" if name in ("next","fresh") else "turn"
                commits = []
                persistent = name in ("series","continuous","default")
                store = Checkpoints(Path(temp)/(name+".npz"),key,committed=commits.append) if persistent else None
                carried = (store.memory if persistent else
                           memory if name=="next" else None)
                def factory(*args):
                    trial = Trial(*args,memory=carried)
                    if repeat and persistent:
                        trial.store = store
                    if name not in ("pan","cl694","default"):
                        trial.pan = Adapter(trial.views,role!="sweep")
                    return trial
                trials = []
                with rotate(world,physics,degrees,duration,kind) as truth, (store or nullcontext()):
                    out = bench.play(world,model,rig,seed+(10000 if kind=="next" else 0),
                                     role,skew,audit=trials.append,factory=factory)
                    if persistent:
                        store.update(trials[0].drop.learner,10.,final=True)
                trial = trials[0]
                if name=="pivot":
                    learner = trial.drop.learner
                    path = Path(temp)/f"{seed}.npz"
                    with Checkpoints(path,key) as store:
                        store.update(learner,0.,final=True)
                    memory = Checkpoints(path,key).memory
                    for k,v in vars(learner.export()).items():
                        np.testing.assert_array_equal(v,getattr(memory,k))
                if persistent and repeat:
                    restored = Checkpoints(store.path,key).memory
                    for k,v in vars(trial.drop.learner.export()).items():
                        np.testing.assert_array_equal(v,getattr(restored,k))
                    assert commits==sorted(set(commits)) and commits[-1]==out["updates"]
                    out["commits"] = commits
                if persistent or name=="next":
                    out["initial_updates"] = 0 if carried is None else carried.updates
                if isinstance(trial.pan,Adapter):
                    out.update(grade(trial.pan,truth,0 if kind=="next" else TURN))
                commands = np.array([r["issued"][:5] for r in trial.session.log])
                actions[name] = commands
                events = world.record()["events"]
                hits = {e["index"]:e["time"] for e in events if e["kind"]=="contact"}
                rises = [hits[e["index"]] for e in events if e["kind"]=="bounce"]
                out["after"] = sum(t>=TURN/60+duration for t in rises)
                if name.endswith("pivot"):
                    other = actions[name.replace("pivot","sweep")]
                    n = min(len(commands),len(other))
                    changed = np.flatnonzero((commands[:n]!=other[:n]).any(axis=1))
                    out["first_change"] = int(changed[0]) if len(changed) else None
                    out["identical"] = bool(np.array_equal(commands,other))
                results[name] = out
            print(seed,{k:(v["score"],v.get("mean_mm"),v.get("degrees")) for k,v in results.items()},flush=True)
            rows.append(dict(seed=seed,skew=skew,degrees=degrees,duration=duration,roles=results))
    root.mkdir(parents=True,exist_ok=True)
    (root/f"{panel}.json").write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=SEEDS)
    parser.add_argument("--repeat",action="store_true")
    args = parser.parse_args()
    if args.repeat and "dev" in args.panels:
        parser.error("Replication uses held panels only")
    model = bench.CL694()
    for panel in args.panels:
        run(panel,model,repeat=args.repeat)
