"""CL2062. Flex twins on the same stationary free releases and signed arms."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import steer_flight56_bank as earlier
from .steer_flight56_bank import bank,live,policy,delivery,stress,COUNT,BLOCK

ROOT = Path("artifacts/cl2062_lift_space")
SPLITS = {"pilot":(620100,16),"practice":(620200,128),"screen":(620600,32),"fresh":(620800,16)}


def matched(seed,n,test):
    # No controller observes this construction.
    rng = np.random.default_rng([seed,620])
    if seed//4%2:
        x,p,law = earlier.matched(seed,n,test)[0]
    else:
        x,p,law = bank.draw(seed,n,test)
    def body(index):
        a = x.copy()
        a[4] = index
        return a,stress.fitted.parameters(np.broadcast_to(a,(n,len(a))),p[:,115:118],p[:,118:121]),law
    return body(1),body(rng.choice([0,2,3]))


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
            rng = np.random.default_rng([seed,622])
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
        raise ValueError("Use full camera histories for new transfers")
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
