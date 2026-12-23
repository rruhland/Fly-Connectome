"""Control 21. Closed-loop steering from the public probe response."""
import argparse
from contextlib import closing
import json

import numpy as np

from scripts.continual.bounce_steering import Center, Regularized
from .steering_score import ROOT, TestDrop, study
from .transfer_score import report

SCREEN = dict(mixed=14001,load=17301)
HELD = dict(nominal=17801,load=17901,switch=18001)
CONTINUOUS = dict(nominal=18101,load=18201,switch=18301)
ROLES = ("fresh","carry","online","both","fixed","location","reverse")


def examples():
    return [r for j in range(4) for row in json.loads((ROOT/f"probe-{j}.json").read_bytes())
            for r in row["records"]]


def run(panel,model,*,held=False,audit=None,continuous=False):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    bench = study.bench
    confirmation = CONTINUOUS if continuous else HELD
    first = (confirmation if held else SCREEN)[panel]
    path = (ROOT.parent/"control22" if continuous else ROOT)/("held" if held else "screen")
    roles = ROLES+(("cold","cl694","frozen","reset") if held else ())
    if audit is not None:
        roles = ("fresh","online","reverse")
    initial = examples()
    modes = ("fixed","location","reverse")
    learner = Regularized if continuous else Center
    policies = {k:learner(initial,k if k in modes else "online") for k in (*modes,"online","both","cold")}
    history = dict(carry=None,both=None)
    sequence = ["nominal","mixed","load"] if panel=="switch" else [panel]
    rows = []
    for block,regime in enumerate(sequence):
        with closing(WristWorld(physics=study.PANELS[regime][1])) as world:
            bench.move_cameras(physics,world)
            player,_ = bench.build(model,bench.encoder(world),"reset")
            rig = bench.register(world,player.motor.__self__.player.arm)
            for j in range(2*block,2*block+(2 if panel=="switch" else 4)):
                seed = first+j
                degrees = ((3,7),(-2,-6),(1,-9),(-3,8))[j%4]
                results = {}
                policies["reset"] = learner(initial)
                for role in roles:
                    motor = dict(cold="pan_cold",frozen="pan_frozen",cl694="reset").get(role,"pan")
                    policy = policies.get(role)
                    start = policy.count if policy else None
                    def factory(*args):
                        if policy is None:
                            return bench.Attempt(*args,memory=history.get(role))
                        return TestDrop(*args,policy=policy,memory=history.get(role))
                    trials = []
                    with study.change_view(world,physics,degrees):
                        result = bench.play(world,model,rig,seed,motor,(1,-1)[j%2],
                                            factory=factory,audit=trials.append)
                    trial = trials[0]
                    if role in history:
                        history[role] = trial.drop.learner.export()
                    commands = np.asarray([x["issued"][:5] for x in trial.session.log])
                    if role=="fresh":
                        baseline = commands
                    n = min(len(commands),len(baseline))
                    diff = np.flatnonzero((commands[:n]!=baseline[:n]).any(axis=1))
                    result["first_change"] = int(diff[0]) if len(diff) else None
                    if policy:
                        trace = trial.steering
                        result["steering"] = dict(initial=start,final=policy.count,
                            turns=len(trace.turns),paired=len(trace.records),
                            adjusted=sum(int(np.any(x.cue)) for x in trace.turns),
                            effect=policy.fit()[-1].tolist())
                    results[role] = result
                    if audit is not None:
                        audit(world,model,seed,role,trial,result)
                print(panel,seed,{k:r["score"] for k,r in results.items()},flush=True)
                rows.append(dict(seed=seed,regime=regime,roles=results))
    if audit is not None:
        archived = json.loads((path/f"{panel}.json").read_bytes())
        for r,old in zip(rows,archived,strict=True):
            for role in roles:
                assert r["roles"][role]==old["roles"][role]
        return rows
    if not held:
        prior = json.loads((ROOT.parent/"control20"/f"{panel}.json").read_bytes())
        for row,old in zip(rows,prior,strict=True):
            assert row["seed"]==old["seed"]
            for role in ("fresh","carry"):
                assert row["roles"][role]["rises"]==old["roles"][role]["rises"]
    path.mkdir(exist_ok=True,parents=True)
    (path/f"{panel}.json").write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+")
    parser.add_argument("--held",action="store_true")
    parser.add_argument("--continuous",action="store_true")
    args = parser.parse_args()
    model = study.bench.CL694()
    report([r for panel in args.panels for r in run(panel,model,held=args.held,continuous=args.continuous)])
