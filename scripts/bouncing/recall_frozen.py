"""Shadow motor transfer on a frozen controller's acknowledged movements."""
import argparse
from contextlib import closing
from itertools import groupby
import json

import numpy as np

from scripts.continual.bounce_recall import Recall
from .encounter import Encounter
from .recall_score import PANELS, ROOT, study


def measure(model,trial,memory):
    carry = Encounter(model,trial.home,"pan",memory=memory)
    fresh = Encounter(model,trial.home,"pan")
    shadow = Recall(carry.learner,fresh.learner)
    if trial.active is None:
        raise ValueError("Expected an observed descent")
    start = shadow.model.n
    log = trial.session.log
    for i,row in enumerate(log):
        if row["sampled"]>=trial.active:
            shadow.observe(2*i,row["q"][:5],row["ref"][:5])
            shadow.acknowledge(row["issued"][:5])
    last = trial.last_feedback
    if last and last["sampled"]>log[-1]["sampled"]:
        shadow.observe(2*len(log),last["q"],last["ref"])
    result = shadow.errors()
    assert shadow.model.n-start==result["rms_ticks"]["pairs"]
    return shadow.export(),dict(start=start,end=shadow.model.n,**result)


def run(model,panel):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    bench = study.bench
    source = json.loads((ROOT/f"{panel}.json").read_bytes())
    memory = None
    out = []
    for regime,group in groupby(source,key=lambda row:row["regime"]):
        with closing(WristWorld(physics=study.PANELS[regime][1])) as world:
            bench.move_cameras(physics,world)
            policy,_ = bench.build(model,bench.encoder(world),"reset")
            rig = bench.register(world,policy.motor.__self__.player.arm)
            for row in group:
                trials = []
                with study.change_view(world,physics,row["degrees"]):
                    observed = bench.play(world,model,rig,row["seed"],"pan_frozen",
                                          row["skew"],audit=trials.append)
                saved = row["roles"]["frozen"]
                assert all(value==saved[k] for k,value in observed.items())
                memory,errors = measure(model,trials[0],memory)
                print(row["seed"],errors["rms_ticks"],flush=True)
                out.append(dict(seed=row["seed"],**errors))
    root = ROOT/"frozen"
    root.mkdir(exist_ok=True)
    (root/f"{panel}.json").write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    return out


def report(rows):
    for key in ("rms_ticks","short_rms_ticks","motion_rms_ticks","hold_rms_ticks"):
        selected = [r[key] for r in rows if r["start"] and r[key]]
        n = np.array([x["pairs"] for x in selected])
        values = np.array([[x[k] for k in ("fresh","saved","blend")] for x in selected])
        print(key,n.sum(),np.sqrt(np.average(values**2,axis=0,weights=n)).round(5),
              (values[:,1:]<values[:,0,None]).sum(axis=0))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    args = parser.parse_args()
    model = study.bench.CL694()
    report([r for panel in args.panels for r in run(model,panel)])
