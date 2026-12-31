"""Causal feedback from current observations and an estimate from prior attempts."""
from dataclasses import dataclass
import numpy as np

from . import field_rates

SEED=2060444
SIZE=256
CENTER=np.array([.65,0.,0.,0.])
SCALE=np.array([.10,.06,.85,1.])


class State:
    def __init__(self):
        self.trace=np.zeros(8)
        self.last=None

    def sense(self,ref,rate,q,dq,prior,cue,now):
        h,s=cue.height,cue.speed
        y=np.r_[(h-.068)/.070,s/1.25,cue.lateral/.050,cue.side_speed/.30,
                ref.mean()/20.,rate.mean()/6.,(ref-q).mean()/10.,dq.mean()/5.]
        y=np.clip(y,-2.,2.)
        d=0. if self.last is None else s-self.last
        self.last=s
        out=np.r_[1.,y,abs(y[1]),y[1]*y[0],d/1.5,(now-cue.stamp)/.065,
                  ref/24.,rate/6.,q/24.,(ref-q)/14.,dq/6.,prior/6.,
                  self.trace,y-self.trace]
        self.trace+=.31*(y-self.trace)
        return np.clip(out,-2.,2.)


def context(x,history,mode):
    z=np.atleast_2d((np.asarray(history)-CENTER)/SCALE).clip(-2.,2.)
    if mode=="erase":
        z=np.zeros_like(z)
    elif mode=="opposite":
        z=z*np.array([-1.,-1.,-1.,1.])
    elif mode!="full":
        raise ValueError("unknown evidence")
    return np.column_stack((np.atleast_2d(x),z))


@dataclass(frozen=True)
class Motor:
    directions: np.ndarray
    phase: np.ndarray
    output: np.ndarray

    def expose(self,x):
        hidden=np.cos(x@self.directions+self.phase)*.31
        return np.column_stack((x,hidden))

    def rate(self,x,state,mode,prior,ref,rate):
        z=context(x,state,mode)
        delta=self.expose(z)@self.output
        if not np.isfinite(delta).all():
            raise ValueError("bad correction")
        step=prior+np.clip(delta[0],-3.,3.)
        return field_rates.bound(step,ref,rate)

    def save(self,path):
        with path.open("xb") as f:
            np.savez_compressed(f,directions=self.directions,phase=self.phase,output=self.output)


def load(path):
    with np.load(path,allow_pickle=False) as data:
        return Motor(*(data[k] for k in ("directions","phase","output")))


def train(inputs,values,w):
    rng=np.random.default_rng(SEED)
    dim=inputs.shape[1]
    basis=rng.standard_normal((dim,SIZE))
    # Retain a range of bandwidths in the optical and proprioceptive state.
    basis*=np.linspace(.95,3.10,SIZE)/np.sqrt(dim)
    phase=rng.uniform(0.,2.*np.pi,SIZE)
    mem=Motor(basis,phase,None)
    x=mem.expose(inputs)
    penalty=np.diag(np.r_[np.full(dim,4.),np.full(SIZE,2.)])
    z=x.T*w
    beta=np.linalg.solve(z@x+penalty,z@values)
    return Motor(basis,phase,beta)
