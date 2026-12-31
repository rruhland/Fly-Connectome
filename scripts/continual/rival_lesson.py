"""CL2033. Read a correction from the expected ball position relative to the face."""
from dataclasses import dataclass

import numpy as np


def key(f):
    a,b,t,u,v,w=f
    return np.array([(abs(a)-.22)/.09,(b-.98)/.064,(t-.38)/.070,u*np.sign(a)/.52,
                     (v+3.65)/.84,w/.67])


def error(ball,face,s):
    """Two tangent components in the optically fitted arm coordinates."""
    gap=ball-face[...,:3]
    normal=face[...,3:6]
    free=gap-normal*(gap*normal).sum(axis=-1,keepdims=True)
    return np.stack((s*free[...,0],free[...,2]),axis=-1)


def expectation(model,shift,f,z):
    pose=model.pose(z[:5])[0]
    pose[:3]+=shift
    v=f[3:6]
    t=z[10]/60.-f[2]
    acc=np.array([0.,0.,-9.81])-.13*np.linalg.norm(v)*v
    ball=np.array([f[0],-1.53,f[1]])+t*(v+.5*t*acc)
    return error(ball,pose,np.sign(f[0]))


class Sight:
    """Observe a near pass from public optical readings and the measured joints."""
    def __init__(self,model,shift,s):
        self.model,self.shift,self.sign=model,shift,s
        self.distance=.20
        self.value=None
        self.departure=None

    def see(self,packet,q):
        if packet is None:
            return
        b=np.asarray(packet)
        if b.shape!=(6,) or not np.isfinite(b).all() or b[1]>-1.04:
            return
        if b[4]>.2:
            if self.value is not None and self.departure is None:
                self.departure=b[3:].copy()
            return
        if b[4]>-.85 or self.departure is not None:
            return
        pose=self.model.pose(np.array(q[:5]))[0]
        pose[:3]+=self.shift
        dist=np.linalg.norm(b[:3]-pose[:3])
        if dist<self.distance:
            self.distance=dist
            self.value=error(b[:3],pose,self.sign)


class Memory:
    """Accumulate local bias from actual near passes. No outcome or release index."""
    def __init__(self,mode):
        if mode not in ("carry","frozen","opposite","latest"):
            raise ValueError(mode)
        self.mode=mode
        self.entries=[]

    def read(self,x):
        if not self.entries:
            return np.zeros(2)
        if self.mode=="latest":
            return self.entries[-1][1]*.5
        a,b=map(np.array,zip(*self.entries))
        w=np.exp(-.24*((a-x)**2).sum(axis=1))
        return (w@b)/(1.75+w.sum())

    def update(self,x,predicted,observed):
        if self.mode=="frozen" or observed is None:
            return
        delta=np.clip(observed-predicted,-.065,.065)
        self.entries.append((x.copy() if self.mode!="opposite" else -x,delta.copy()))


@dataclass(frozen=True)
class Acquired:
    centers: np.ndarray
    inverse: np.ndarray

    def read(self,x,miss):
        w=np.exp(-.46*((self.centers-x)**2).sum(1))
        if w.sum()<1.e-8:
            return np.zeros(11)
        # Blend fixed motor readouts. Preserve movements with room at the rim.
        matrix=np.average(self.inverse,axis=0,weights=w)
        d=miss-np.array([0.,.006])
        radial=np.linalg.norm(d)
        delta=matrix@(-d*max(0.,1.-.022/max(radial,1.e-8)))
        return delta/max(1.,abs(delta).max()/3.6,np.linalg.norm(delta)/5.)


def learn(training):
    """Fit one local inverse per practiced family, then discard the simulator."""
    points=np.stack([key(r["f"]) for r in training])
    movement=np.array([r["offsets"] for r in training])
    approach=np.array([[g["approach"] for g in r["grades"]] for r in training])
    sign=np.sign([r["f"][0] for r in training])[:,None]
    values=error(approach[...,1:4],approach[...,4:10],sign)
    normals=approach[...,[7,9]]*np.stack((sign,np.ones_like(sign)),axis=-1)
    y=np.concatenate((values,.085*normals),axis=-1)
    change=np.clip(y-y[:,:1],-.044,.044)
    # Covariances within a stroke, then across nearby public arrivals.
    xx=movement.transpose(0,2,1)@movement
    xy=movement.transpose(0,2,1)@change
    matrices=[]
    for x in points:
        w=np.exp(-.72*((points-x)**2).sum(1))
        w/=w.sum()
        joint=np.linalg.solve(np.einsum("i,ijk->jk",w,xx)+2.*np.eye(11),
                              np.einsum("i,ijk->jk",w,xy))
        matrices.append(np.linalg.solve(joint@joint.T+.0045**2*np.eye(11),joint[:,:2]))
    return Acquired(points,np.stack(matrices))
