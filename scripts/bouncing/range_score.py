"""Vision 10. Diagnostic ball truth stays outside controller and replay."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.continual.bounce_range import Range
from . import attempt_score as bench
from .component_score import Components, panel_scores, summary

ROOT = Path("artifacts/real_bouncing/vision10")
SEEDS = dict(dev=473,nominal=13201,load=13301,lag=13401)
ROLES = ("reset","compete","plain","motor","corrected_frozen","corrected","fixed","corrected_cold")


class Experiment(Components):
    def __init__(self,session,views,model,role,start):
        base = dict(corrected_frozen="plain",corrected="motor",
                    fixed="motor",corrected_cold="cold").get(role,role)
        super().__init__(session,views,model,base,start)
        if base=="cold":
            self.drop.goal.height = self.drop.goal.direction = False
        self.correction = (Range(views.fit.fixed,self.center,adaptive=role!="fixed")
                           if base!=role else None)

    def reconstruct(self,t,blade,pair):
        p = super().reconstruct(t,blade,pair)
        if self.correction is None:
            return p
        return self.correction.observe(t,p,pair)


def same_frames(trial,truth,adaptive):
    filter_ = Range(trial.views.fit.fixed,trial.center,adaptive=adaptive)
    errors = []
    total = 0
    for row,(_,a,b) in zip(trial.samples,trial.marks,strict=True):
        t,p = row["stamp"],row["point"]
        adjusted = filter_.observe(t,p,(a,b))
        if p is None or t<.5:
            continue
        total += 1
        tick = round(60*(t-.5))
        if not np.array_equal(adjusted,p):
            target = truth[tick]
            errors.append([round(float(1000*np.linalg.norm(x-target)),3) for x in (p,adjusted)])
    return dict(frames=total,errors_mm=errors)


def run(panel,model):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    rows = []
    with closing(WristWorld(physics=bench.PANELS[panel][1])) as world:
        bench.move_cameras(physics,world)
        policy,_ = bench.build(model,bench.encoder(world),"reset")
        rig = bench.register(world,policy.motor.__self__.player.arm)
        capture = bench.capture
        def record(scene,phase):
            truth[scene.ticks] = scene.arena.ball.copy()
            return capture(scene,phase)
        for j in range(2 if panel=="dev" else 4):
            seed = SEEDS[panel]+j
            skew = (0,1)[j] if panel=="dev" else (1,-1)[j%2]
            roles = {}
            for role in ROLES:
                trials,truth = [],{}
                with patch.object(bench,"capture",record):
                    out = bench.play(world,model,rig,seed,role,skew,
                                     factory=Experiment,audit=trials.append)
                trial = trials[0]
                if role=="motor":
                    out["adaptive"] = same_frames(trial,truth,True)
                    out["constant"] = same_frames(trial,truth,False)
                out["changes"] = trial.correction.changes if trial.correction else 0
                out["band"] = sum(.12<=z<=.20 for z in out["rises"])
                roles[role] = out
            print(seed,{r:v["score"] for r,v in roles.items()},flush=True)
            rows.append(dict(seed=seed,skew=skew,roles=roles))
    data = dict(scores=panel_scores(rows),rows=rows)
    (ROOT/f"{panel}.json").write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    return rows


def report(rows):
    summary(rows)
    for mode in ("adaptive","constant"):
        pairs = [r["roles"]["motor"][mode] for r in rows]
        errors = np.array([x for p in pairs for x in p["errors_mm"]])
        if len(errors):
            print(mode,len(errors),sum(p["frames"] for p in pairs),
                  errors.mean(axis=0),sum(errors[:,0]<errors[:,1]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=SEEDS)
    args = parser.parse_args()
    model = bench.CL694()
    report([r for panel in args.panels for r in run(panel,model)])
