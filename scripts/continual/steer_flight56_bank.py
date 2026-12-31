"""CL2056. Matching uncertain incoming paths across opposite tilt and spin hypotheses."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import adaptive_drift52_bank as bank
from .adaptive_drift52_bank import policy,live,delivery,stress

ROOT = Path("artifacts/cl2056_steer_flight")
SPLITS = {"pilot":(560100,16),"practice":(560200,128),"screen":(560600,32),"fresh":(560800,16)}
COUNT = 6
BLOCK = 16


def matched(seed,n,test):
    x,_,law = bank.draw(seed,n,test)
    rng = np.random.default_rng([seed,561])
    size = 1.2 if test else 1.
    side_bias = rng.uniform(-.038,.038)
    p = rng.uniform([-.007,-.014,.161],[.007,.014,.269],(n,3))
    v = rng.uniform([-.022,-.095,0.],[.022,.095,0.],(n,3))
    v[:,:2] *= size
    v[:,1] += side_bias
    def setup(values):
        return stress.fitted.parameters(np.broadcast_to(values,(n,len(values))),p,v)
    opposite = x.copy()
    opposite[2:4] *= -1.
    return ((x,setup(x),law),(opposite,setup(opposite),law))


def chunk(first,test):
    samples,flags = [],[]
    for seed in range(first,first+BLOCK):
        for side,(x,p,law) in enumerate(matched(seed,COUNT+1,test)):
            actor = live.prior.player("curve")
            memory = policy.Memory()
            row,reading,_ = bank.episode(p[0],law,bank.camera(x,seed,0),actor,np.zeros(policy.DIM),memory.state())
            actor.update(reading)
            memory.add(row["record"])
            flags.append([row["active"],reading is not None,memory.count>0])
            rng = np.random.default_rng([seed,562])
            for j,entry in enumerate(p[1:],1):
                start = bank.cue(bank.camera(x,seed,j),entry,law)
                delay = round(np.clip((x[0]+rng.uniform(9.,36.))*.6,21.,58.))
                noise = rng.normal(0.,1.12,bank.TICKS)
                noise[rng.random(bank.TICKS)<.030] = np.nan
                samples.append((entry,law,actor.weights(),actor.estimate().values(),memory.state(),start,
                    delay,rng.uniform(.96,1.04),noise,rng.normal(0.,.9,bank.TICKS),seed))
    return bank.Samples(*(np.array(a) for a in zip(*samples))),np.array(flags)


def paths(split):
    if split=="fresh":
        raise ValueError("Use responsive simulation for new paired offers")
    first,total = SPLITS[split]
    for i in range(first,first+total,BLOCK):
        yield i,ROOT/f"{split}-{i}.npz"


def build(split):
    for i,path in paths(split):
        if path.exists():
            continue
        start = process_time()
        group,flags = chunk(i,split=="screen")
        elapsed = process_time()-start
        with path.open("xb") as f:
            np.savez_compressed(f,**vars(group),cpu=elapsed,flags=flags)
        print(split,i,round(elapsed,2),flags.sum(0),sum(group.start<bank.TICKS),flush=True)


def load(split):
    batches = []
    for i,path in paths(split):
        with np.load(path,allow_pickle=False) as f:
            assert np.array_equal(f["seed"],np.repeat(np.arange(i,i+BLOCK),2*COUNT))
            batches.append(dict(f))
    return bank.Samples(*(np.concatenate([b[k] for b in batches]) for k in bank.Samples.__annotations__))


if __name__=="__main__":
    for split in sys.argv[1:]:
        build(split)
