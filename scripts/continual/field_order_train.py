"""CL1977. Paired movement practice with optional measured motion loss."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from time import process_time
import sys
import numpy as np

from . import field_order as movement,field_budget_train as prior
from .field_budget_train import c,d,motor,train,audit

ROOT = Path("artifacts/cl1977_field_order")
PLAN = ROOT/"PROTOCOL.md"
SEED = 197701
MODES = ("both","raised","both_smooth","raised_smooth")


@contextmanager
def using(mode):
    if mode not in MODES:
        raise ValueError(mode)
    def step(*args):
        return movement.action(*args,mode.startswith("raised"))
    with patch.object(motor,"rates",step):
        yield


def penalty(q,reference):
    """Every pitch, no contact-based window. Include any holds within the trial."""
    dq = np.diff(q,axis=1)
    jerk = np.diff(dq,n=2,axis=1)
    turn = (dq[:,1:]*dq[:,:-1]<0.)&(abs(dq[:,1:]-dq[:,:-1])>.9)
    cost = np.minimum((jerk/3.)**2,24.).sum(axis=(1,2))
    ref = np.diff(reference,n=2,axis=1)
    return .0020*cost+.010*turn.sum(axis=(1,2))+.00016*np.sum(ref*ref,axis=(1,2))


def one(arm,drops,smooth):
    if not smooth:
        return train.play(drops,arm)
    score,(samples,u,active,_,_)=train.play(drops,arm,trace=True)
    q=samples[:,:,-1,2:5]
    return score-penalty(q,u[:,:,1:4])


def practice(mode,size=24,count=24,total=38,epochs=170):
    t0=process_time()
    rng=np.random.default_rng(SEED)
    w0=np.load(prior.path("pulse"))["weights"]
    strategy=train.Population(w0,rng,sigma=.95,size=size)
    log=[]
    with using(mode):
        for k in range(epochs):
            shots = d.draw(rng,count,total,"desk").repeat(size+1)
            w=np.vstack((strategy.mean,strategy.proposals()))
            score=one(np.repeat(w,count,axis=0),shots,mode.endswith("smooth")).reshape(-1,count)
            value=.8*score.mean(1)+.2*np.quantile(score,.25,axis=1)
            strategy.update(value[1:])
            log.append([k,value[0],value[1:].mean(),strategy.scale])
            if k%30==0 or k==epochs-1:
                print(mode,k,np.round(log[-1][1:],3),round(process_time()-t0,2),flush=True)
    with (ROOT/f"{mode}.npz").open("xb") as output:
        np.savez_compressed(output,weights=strategy.mean,seed=SEED,history=log,cpu=process_time()-t0)


if __name__=="__main__":
    for arg in sys.argv[1:] or MODES:
        practice(arg)
