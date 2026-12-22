"""Control 17. Decompose the Control 16 restart effect without scoring inside play."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_transfer import confidence, transfer
from scripts.continual.bounce_compete import Competitive
from . import pan_score as study

ROOT = Path("artifacts/real_bouncing/control17")
ROLES = ("fresh","carry","fit","confidence")
PANELS = {"mixed":14001,"nominal":15001,"load":15101,"switch":15201}


class Trace:
    """Record the weights actually requested by the inverse during decision making."""
    def __init__(self,learner):
        self.learner = learner
        self.start = learner.export()
        self.calls = []
        self.original = learner.model.coefficient
        learner.model.coefficient = self.coefficient

    def coefficient(self,h):
        if h%2==0:
            i = h//2-1
            current = self.learner
            self.calls.append((current.tick,h,float(current.weights()[i])))
        return self.original(h)

    def report(self):
        data = np.asarray(self.calls).reshape(-1,3)
        active = data[data[:,2]>0]
        before = self.start
        after = self.learner.export()
        def mean(rows):
            return None if not len(rows) else round(float(rows[:,2].mean()),5)
        return dict(calls=len(data),weighted=len(active),
                    first_tick=int(active[0,0]) if len(active) else None,
                    weight=mean(data),early_weight=mean(data[data[:,0]<60]),
                    initial_updates=before.updates,initial_count=int(before.count.sum()),
                    new_count=int((after.count-before.count).sum()),
                    short_delta=(after.evidence[:7]-before.evidence[:7]).round(4).tolist())


def factory_for(bench,role,memory,traces):
    def factory(*args):
        if role in ("frozen","cl694"):
            return bench.Attempt(*args)
        part = "confidence" if role in ("cold","displaced") else role
        trial = bench.Attempt(*args,memory=transfer(memory,part))
        if role=="cold":
            trial.drop.learner = Competitive(trial.drop.player)
        learner = trial.drop.learner
        confidence(learner,memory,part)
        if role=="displaced":
            for x in (learner.count,learner.evidence):
                x[:] = np.roll(x,len(x)//2)
        traces.append(Trace(learner))
        return trial
    return factory


def finish(trace,role,prior):
    current = trace.learner.export()
    if role=="displaced" and prior is not None:
        # Only the readout is displaced. Write this drop back at true horizons.
        current.count += prior.count-trace.start.count
        current.evidence += prior.evidence-trace.start.evidence
    return current


def run(panel,model,*,panels=PANELS,roles=ROLES,root=ROOT,reverse=False,make=factory_for):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    bench = study.bench
    history = {k:None for k in roles}
    rows = []
    sequence = (["nominal","nominal","mixed","mixed","load","load"]
                if panel=="switch" else [panel]*4)
    if reverse:
        sequence.reverse()
    for index in range(0,len(sequence),2 if panel=="switch" else 4):
        regime = sequence[index]
        with closing(WristWorld(physics=study.PANELS[regime][1])) as world:
            bench.move_cameras(physics,world)
            policy,_ = bench.build(model,bench.encoder(world),"reset")
            rig = bench.register(world,policy.motor.__self__.player.arm)
            for j in range(index,index+(2 if panel=="switch" else 4)):
                seed = panels[panel]+j
                degrees = ((3,7),(-2,-6),(1,-9),(-3,8))[j%4]
                skew = (1,-1)[j%2]
                results = {}
                for role in roles:
                    traces = []
                    factory = make(bench,role,history[role],traces)
                    base = {"frozen":"pan_frozen","cold":"pan_cold","cl694":"reset"}.get(role,"pan")
                    trials = []
                    with study.change_view(world,physics,degrees):
                        result = bench.play(world,model,rig,seed,base,skew,
                                            factory=factory,audit=trials.append)
                    if traces:
                        result["trace"] = traces[0].report()
                        history[role] = finish(traces[0],role,history[role])
                    if hasattr(trials[0],"alignment"):
                        result["readouts"] = trials[0].alignment.summary()
                    commands = np.array([x["issued"][:5] for x in trials[0].session.log])
                    if role=="fresh":
                        baseline = commands
                    n = min(len(commands),len(baseline))
                    changed = np.flatnonzero((commands[:n]!=baseline[:n]).any(axis=1))
                    result["first_change"] = int(changed[0]) if len(changed) else None
                    results[role] = result
                print(panel,seed,{k:r["score"] for k,r in results.items()},flush=True)
                rows.append(dict(seed=seed,regime=regime,skew=skew,degrees=degrees,roles=results))
    (root/f"{panel}.json").write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())
    return rows


def report(rows):
    for name in rows[0]["roles"]:
        ys = [row["roles"][name] for row in rows]
        scores = np.array([y["score"] for y in ys])
        diff = scores-np.array([r["roles"]["fresh"]["score"] for r in rows])
        rises = np.array([x for y in ys for x in y["rises"]])
        print(name,scores.sum(),sum(y["early"] for y in ys),
              sum((rises>=.12)&(rises<=.20)),round(np.abs(rises-.16).mean()*1000,2),
              diff.tolist(),diff.sum()-diff.max())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    model = study.bench.CL694()
    report([row for panel in parser.parse_args().panels for row in run(panel,model)])
