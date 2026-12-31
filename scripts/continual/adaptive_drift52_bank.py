"""CL2052. Development worlds and earlier public history, isolated from acting logic."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import adaptive_drift52 as policy, desk_stress49 as stress
from . import response_rate39_bank as signed
from .desk_stress49 import live,delivery,dev,trial

ROOT = Path("artifacts/cl2052_adaptive_drift")
PARTS = dict(develop=(520100,256),screen=(520600,64))
SIZE = 16
COUNT = 6
TICKS = 42


@lru_cache(maxsize=1)
def original():
    with np.load(stress.previous.MOTOR) as f:
        return f["params"]


def draw(seed,n,test=False):
    """Sample a setting and independent releases. No correction to any launch."""
    rng = np.random.default_rng(seed)
    uniform = rng.uniform
    sign = rng.choice((-1.,1.))
    strong = seed%2==1
    tilt = sign*uniform(2.8,6.7) if strong else uniform(-1.6,1.6)
    spin = sign*uniform(-6.,15.) if strong else -sign*uniform(8.,28.)
    soft = seed%4 in (0,1)
    damping,recoil = (0.,0.) if soft else (uniform(.21,.48),uniform(.002,.039))
    age = uniform(28.,62.) if test else uniform(34.,54.)
    e = uniform(.565,.697) if soft else uniform(.48,.68)
    x = np.array([age,1.,tilt,spin,rng.integers(0,4),uniform(.10,.28),e,damping,recoil])
    p = np.column_stack([uniform(-.006,.006,n),uniform(-.013,.018,n)*sign,uniform(.168,.265,n)])
    v = np.column_stack([uniform(-.028,.028,n),uniform(-.174,.017,n)*sign,np.zeros(n)])
    if test:
        p[:,0] *= 2.
        v[:,1] += rng.normal(0.,.035,n)
    params = stress.fitted.parameters(np.broadcast_to(x,(n,len(x))),p,v)
    kernel = signed.profile(seed,"test" if test else "train")
    return x,params,kernel


def camera(condition,seed,j):
    with patch.object(stress,"SEED",seed*100):
        return stress.camera(condition,0,j,"proxy")


class Session(trial.Session):
    def install(self,parameters,context):
        self.gain = policy.gains(parameters,context)

    def infer(self,ref,rate,q,dq,cue):
        old = self.weights
        self.weights = policy.adapt(self.gain,old[None],q[None],dq[None],
                                    np.array([cue.height]),np.array([cue.speed]),np.array([cue.lateral]))[0]
        try:
            return super().infer(ref,rate,q,dq,cue)
        finally:
            self.weights = old


def session(actor,parameters,context):
    steer,cues = live.coefficients("side")
    agent = Session(actor.weights(),steer,actor.estimate().values(),cues=cues,empty=None)
    agent.attach(original(),0.)
    agent.install(parameters,context)
    agent.noise = 0.
    agent.vision = live.replay.Optics("paired")
    return agent


def episode(p,kernel,sensor,actor,parameters,context):
    player = session(actor,parameters,context)
    with patch.object(live.s,"c",delivery.Apparatus(kernel)):
        row,log,dense = live.s.run(p,player,live.replay.Delivery(sensor,player.vision),details=True)
    row.pop("decision_ms")
    dev.audit(p,kernel,row,dense)
    live.replay.verify(row)
    trace = policy.Trace()
    for obs,request,receipt in log:
        trace.observe(obs,request,receipt)
    reading = trace.reading()
    record = trace.evidence(reading)
    row.update(record=record,reading=live.records.bank.pack(reading),
               late=bool(row["active"] and row["hits"] and row["start"]/30>=row["hits"][0][3]),
               reason=next((q.reason for _,q,_ in log if q.ended),"timeout" if row["active"] else "waiting"))
    return row,reading,log


def cue(sensor,p,law):
    """Record the observed onset only while waiting. Stop when either view can change."""
    arm = delivery.sim.Court(p,law)
    data = arm.start
    optical = live.replay.release_optics.Observer()
    for k in range(10):
        frames = sensor.step(data)
        if optical.read(float(data[-1,0]),sensor.blade,frames).paired:
            return k
        data = arm.step(np.zeros((1,5)),dense=True)[0]
    return TICKS


@dataclass
class Samples:
    params:np.ndarray
    law:np.ndarray
    weights:np.ndarray
    state:np.ndarray
    context:np.ndarray
    start:np.ndarray
    delay:np.ndarray
    scale:np.ndarray
    vertical:np.ndarray
    horizontal:np.ndarray
    seed:np.ndarray

    def take(self,idx):
        return Samples(*(v[idx] for v in vars(self).values()))


def chunk(first,count,test):
    rows,flags = [],[]
    for seed in range(first,first+count):
        rng = np.random.default_rng([seed,52])
        x,p,law = draw(seed,COUNT+1,test)
        actor = live.prior.player("curve")
        memory = policy.Memory()
        row,r,_ = episode(p[0],law,camera(x,seed,0),actor,np.zeros(policy.DIM),memory.state())
        actor.update(r)
        memory.add(row["record"])
        flags.append([row["active"],r is not None,memory.count>0])
        for j,s in enumerate(p[1:],1):
            start = cue(camera(x,seed,j),s,law)
            delay = round(np.clip((x[0]+rng.uniform(9.,36.))*.6,21.,58.))
            noise = rng.normal(0.,1.12,TICKS)
            noise[rng.random(TICKS)<.030] = np.nan
            rows.append((s,law,actor.weights(),actor.estimate().values(),memory.state(),start,
                         delay,rng.uniform(.96,1.04),noise,rng.normal(0.,.9,TICKS),seed))
    return Samples(*(np.array(v) for v in zip(*rows))),np.array(flags)


def paths(name):
    first,count = PARTS[name]
    for index in range(first,first+count,SIZE):
        yield index,ROOT/f"{name}-{index}.npz"


def load(name):
    batches = []
    for first,path in paths(name):
        with np.load(path,allow_pickle=False) as f:
            assert np.array_equal(np.repeat(np.arange(first,first+SIZE),COUNT),f["seed"])
            batches.append(dict(f))
    return Samples(*(np.concatenate([b[k] for b in batches]) for k in Samples.__annotations__))


def build(name):
    for first,path in paths(name):
        if path.exists():
            continue
        t = process_time()
        data,flags = chunk(first,SIZE,name=="screen")
        elapsed = process_time()-t
        with path.open("xb") as f:
            np.savez_compressed(f,**vars(data),flags=flags,cpu=elapsed)
        print(name,first,flags.sum(0),sum(data.start<TICKS),round(elapsed,2),flush=True)


if __name__=="__main__":
    for k in sys.argv[1:]:
        build(k)
