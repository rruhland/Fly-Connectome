"""Control 16. Is cross-drop checkpoint carry useful under the Vision 12 turns?"""
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import pan_score as study
from .checkpoint import Checkpoints, identity
from .encounter import Encounter

ROOT = Path("artifacts/real_bouncing/control16")
if os.name=="nt":
    ROOT = ROOT/"windows"


def run(panel,model):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    bench = study.bench
    source = json.loads((study.ROOT/f"{panel}.json").read_bytes())
    rows = []
    with closing(WristWorld(physics=study.PANELS[panel][1])) as world, TemporaryDirectory() as temp:
        bench.move_cameras(physics,world)
        q = bench.encoder(world)
        policy,_ = bench.build(model,q,"reset")
        rig = bench.register(world,policy.motor.__self__.player.arm)
        key = identity("sim",Encounter(model,q,"pan").learner)
        for row in source:
            seed = row["seed"]
            with Checkpoints(Path(temp)/"memory.npz",key) as store:
                def carry(*args):
                    return bench.Attempt(*args,memory=store.memory)
                results = {}
                for name,role in (("fresh","pan"),("carry","pan"),("cl694","reset")):
                    trials = []
                    with study.change_view(world,physics,row["degrees"]):
                        result = bench.play(world,model,rig,seed,role,row["skew"],audit=trials.append,
                                            factory=carry if name=="carry" else bench.Attempt)
                    if name=="carry":
                        result["starting_updates"] = store.memory.updates if store.memory else 0
                        store.update(trials[0].drop.learner,0.,final=True)
                    results[name] = result
                for name,role in (("frozen","pan_frozen"),("cold","pan_cold")):
                    with study.change_view(world,physics,row["degrees"]):
                        results[name] = bench.play(world,model,rig,seed,role,row["skew"])
                print(panel,seed,{k:r["score"] for k,r in results.items()},flush=True)
                rows.append(dict(seed=seed,degrees=row["degrees"],skew=row["skew"],roles=results))
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/f"{panel}.json").write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())
    return rows


def report(rows):
    for role in rows[0]["roles"]:
        trials = [r["roles"][role] for r in rows]
        error = [abs(h-.16) for r in trials for h in r["rises"]]
        print(role,sum(r["score"] for r in trials),sum(r["early"] for r in trials),
              round(1000*np.mean(error),2) if error else None)


if __name__=="__main__":
    model = study.bench.CL694()
    report([r for panel in ("nominal","load","mixed") for r in run(panel,model)])
