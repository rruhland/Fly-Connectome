"""CL2000. Acquire a local five-axis change from outcomes of earlier experiments."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from . import rival_lattice as motor

PRACTICE=Path("artifacts/cl1976_rival_lattice/practice.npz")
ROOT=Path("artifacts/cl2000_rival_pressure")
PLAN=ROOT/"PROTOCOL.md"
STRENGTH={"stock":0.,"half":.5,"learned":1.,"more":1.5,"unconditional":1.,"away":-1.}


def inputs(f):
    if not np.isfinite(f).all():
        raise ValueError("incomplete flight estimate")
    x,h,t,u,v,w=f
    return np.array([abs(x)/.105,h/.068,t/.052,u*np.sign(x)/.51,v/.63,w/.73])


def physical(x,l,side):
    # Signed lateral and unsigned forward speed, rise, landing and miss distance.
    return np.stack((side*x[...,2],x[...,3],x[...,4],side*l[...,0],l[...,1],x[...,0]),axis=-1)


@dataclass(frozen=True)
class Memory:
    center: np.ndarray
    scale: np.ndarray
    direction: np.ndarray
    time: np.ndarray
    intercept: np.ndarray
    effect: np.ndarray

    def weight(self,f):
        """Smoothly turn on the learned direction for predicted hanging returns."""
        x=inputs(f)
        pred=self.intercept+(x-self.center)@self.time
        return float(np.clip((2.90-pred[1])/.42,0.,1.)*np.clip((pred[2]-3.30)/.51,0.,1.))

    def commands(self,f,z,ref,limits,mode):
        amount=STRENGTH[mode]*(1. if mode=="unconditional" else self.weight(f))
        return motor.issue(self.direction*amount,z,ref,f,limits)


def train(data):
    f,z=data["f"],data["z"]
    k=data["legal"].astype(bool)
    # Only the local regressions see idealized practice outcomes.
    y=physical(data["exit"],data["landing"],np.sign(f[:,0])[:,None])
    scale=np.array([.43,.28,.30,.45,.24,.034])
    targets=np.array([0.,.40,-.29,0.,.17,0.])
    complete=k[:,0]
    paired=complete[:,None]&k
    x=z[paired]
    b=(y-y[:,:1])[paired]/scale
    # Retain local penalties for moving away from a previously legal action.
    failed=z[complete[:,None]&~k]
    penalty=np.eye(11)*.052+.042*failed.T@failed/max(len(failed),1)
    change=np.linalg.solve(x.T@x+7.*np.eye(11),x.T@b)
    delta=np.linalg.solve(change@change.T+penalty,change@(targets/scale))
    delta/=max(np.max(np.abs(delta))/1.45,np.linalg.norm(delta)/2.,1.)
    features=np.stack([inputs(q) for q in f[complete]])
    center=features.mean(0)
    features-=center
    intercept=y[complete,0].mean(0)
    time=np.linalg.solve(features.T@features+7.*np.eye(6),
                         features.T@(y[complete,0]-intercept))
    return Memory(center,scale,delta,time,intercept,change*scale)
