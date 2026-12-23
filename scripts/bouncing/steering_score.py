"""Control 21. Identify the public response to randomized transverse cues."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_steering import Probe, Steering, response
from . import pan_score as study
from .attempt import Attempt

ROOT = Path("artifacts/real_bouncing/control21")


class TestDrop(Attempt):
    def __init__(self,*args,policy,memory=None):
        super().__init__(*args,memory=memory)
        self.steering = Steering(self.drop.player,policy)

    def observe(self,tick,q,reference):
        index = len(self.samples)
        super().observe(tick,q,reference)
        if self.active is None:
            return
        self.steering.before(self.session.last,q)
        for sample in self.samples[index:]:
            t = sample["stamp"]
            joints = self.views.position(t)
            delta = None
            if sample["stereo"] and sample["point"] is not None and joints is not None:
                delta = np.asarray(sample["point"])-self.drop.player.arm.pose(joints)[0,:3]
            self.steering.capture(t,delta)

    def cycle(self,data,deadline):
        row = super().cycle(data,deadline)
        if self.active is not None:
            self.steering.commit(row)
        return row


def experiment(model,stream):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    bench = study.bench
    rows = []
    with closing(WristWorld()) as world:
        bench.move_cameras(physics,world)
        player,_ = bench.build(model,bench.encoder(world),"reset")
        rig = bench.register(world,player.motor.__self__.player.arm)
        for i in range(4):
            seed = 473+i
            degrees = ((3,7),(-2,-6),(1,-9),(-3,8))[i]
            trials = []
            def factory(*args):
                return TestDrop(*args,policy=Probe(stream*100+i))
            with study.change_view(world,physics,degrees):
                out = bench.play(world,model,rig,seed,"pan",(1,-1)[i%2],
                                 factory=factory,audit=trials.append)
            trace = trials[0].steering
            rows.append(dict(seed=seed,stream=stream,rises=out["score"],end=out["end"],
                             turns=len(trace.turns),records=trace.records))
            print(seed,stream,out["score"],len(trace.turns),len(trace.records),flush=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/f"probe-{stream}.json").write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())


def report():
    rows = [r for j in range(4) for r in json.loads((ROOT/f"probe-{j}.json").read_bytes())]
    records = [record for r in rows for record in r["records"]]
    seeds = np.array([r["seed"] for r in rows for _ in r["records"]])
    fit = response(records)
    rng = np.random.default_rng(202)
    null = []
    for i in range(1000):
        order = np.arange(len(seeds))
        for seed in np.unique(seeds):
            mask = seeds==seed
            order[mask] = rng.permutation(order[mask])
        null.append(response(records,order)[-1])
    result = dict(turns=sum(r["turns"] for r in rows),pairs=len(records),
                  rises=sum(r["rises"] for r in rows),fit=fit.tolist(),
                  fraction=((1+(np.abs(null)>=np.abs(fit[-1])).sum(axis=0))/1001).tolist(),
                  omit={str(k):response([r for r,s in zip(records,seeds) if s!=k])[-1].tolist()
                        for k in np.unique(seeds)})
    print(result)
    (ROOT/"response.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("streams",type=int,nargs="*")
    args = parser.parse_args()
    if args.streams:
        model = study.bench.CL694()
        for stream in args.streams:
            experiment(model,stream)
    else:
        report()
