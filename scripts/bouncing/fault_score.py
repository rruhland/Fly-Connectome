"""Body 08. Corrupt only the simulated plant and the in-memory bus measurements."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from . import attempt_score as bench
from .pan_score import PANELS as BASE, change_view

ROOT = Path("artifacts/real_bouncing/body08")
PANELS = dict(dev=(473,{}),sensor=(14101,{}),drive=(14201,BASE["load"][1]),
              mixed=(14301,BASE["mixed"][1]))
ROLES = {"clean":"pan","cl694":"reset","pan":"pan","sense":"sense",
         "last":"sense_last","frozen":"sense_frozen","cold":"sense_cold"}


class Disturbance:
    def __init__(self,panel,seed):
        self.panel = panel
        self.truth = []
        self.previous = None
        self.limited = 0
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def sensor(self,t,actual):
        self.truth.append(actual.copy())
        q = actual.copy()
        if self.panel=="mixed" and t>=0:
            q[:5] += np.deg2rad(self.rng.normal(0.,.055,5))
            if t%34==18:
                q[1:4] = self.previous[1:4]
        self.previous = q.copy()
        if self.panel in ("sensor","mixed","dev") and t>=22 and (t-22)%26==0:
            k = (t-22)//26
            j = 1+(k+self.seed)%4
            q[j] += np.deg2rad((1 if k%2 else -1)*(2.4+.6*((k+self.seed)%3)))
        return q

    def drive(self,t,issued,home,current):
        applied = issued.copy()
        if self.panel in ("mixed","drive","dev"):
            # The register accepted the target. These are downstream limits.
            applied[2] = home[2]+.68*(issued[2]-home[2])
            applied[3] = home[3]+np.clip(issued[3]-home[3],-.009,.009)
            if 28 <= t%72 < 36:
                applied[3] = current[3]
        self.limited += int(not np.array_equal(applied,issued))
        return applied


class Evaluate(bench.Attempt):
    def __init__(self,*args):
        super().__init__(*args)
        self.changed = []

    def observe(self,tick,q,ref):
        super().observe(tick,q,ref)
        if self.feedback is not None:
            for j in np.flatnonzero(self.feedback.mask):
                self.changed.append((tick//2,j,q[j],self.feedback.last[j]))


def run(panel,model,*,panels=PANELS,roles=ROLES,disturbance=Disturbance,root=ROOT,
        factory=Evaluate):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    rows = []
    first,params = panels[panel]
    with closing(WristWorld(physics=params)) as world:
        bench.move_cameras(physics,world)
        policy,_ = bench.build(model,bench.encoder(world),"reset")
        rig = bench.register(world,policy.motor.__self__.player.arm)
        for j in range(2 if panel=="dev" else 4):
            seed = first+j
            skew = (1,-1)[j%2]
            results = {}
            baseline = None
            for name,role in roles.items():
                trials = []
                plant = disturbance("clean" if name=="clean" else panel,seed)
                view = "follow" if panel in ("dev","mixed") else "stable"
                with change_view(world,physics,(2,(-1)**j*6),role=view):
                    out = bench.play(world,model,rig,seed,role,skew,audit=trials.append,
                                     factory=factory,disturbance=plant)
                trial = trials[0]
                commands = [r["issued"] for r in trial.session.log]
                if baseline is None:
                    baseline = commands
                if panel=="standard" and "clean" in roles and name in ("clean","pan","last"):
                    out["same_commands"] = commands==baseline
                if "split" in roles:
                    out["first_change"] = next((i for i,(a,b) in enumerate(zip(
                        commands,baseline)) if a!=b),None)
                errors = []
                for i,axis,before,after in trial.changed:
                    target = plant.truth[i][axis]
                    errors.append([round(float(np.rad2deg(abs(x-target))),5) for x in (before,after)])
                out.update(errors_deg=errors,limited_ticks=plant.limited,
                           band=sum(.12<=z<=.20 for z in out["rises"]))
                results[name] = out
            print(seed,{r:v["score"] for r,v in results.items()},
                  len(results["last"]["errors_deg"]),flush=True)
            rows.append(dict(seed=seed,skew=skew,roles=results))
    (root/f"{panel}.json").write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())
    return rows


def report(rows,roles=ROLES):
    for role in roles:
        trials = [r["roles"][role] for r in rows]
        errors = np.asarray([e for r in trials for e in r["errors_deg"]])
        print(role,*[sum(r[k] for r in trials) for k in ("score","early","band")],
              len(errors),errors.mean(axis=0).round(4) if len(errors) else [],
              sum(errors[:,1]>errors[:,0]) if len(errors) else 0)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    args = parser.parse_args()
    model = bench.CL694()
    report([r for panel in args.panels for r in run(panel,model)])
