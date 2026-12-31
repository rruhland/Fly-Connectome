"""CL2073. Model a different settled joint posture in the same physical frame.

This is an evaluator, not an action generator. All poses are relative to the
original CL1953 neutral so neither the gravity frame nor a ball follows the arm.
"""
from pathlib import Path

import numpy as np

from . import field_court as c, field_rates as rates, receipt_court as sim

ROOT=Path("artifacts/cl2073_ready_stance")
PLAN=ROOT/"PROTOCOL.md"


def pose(p):
    """Implement the preexisting 13-vector kinematic basis in fast_impact.cpp."""
    ready=p[:,:5]
    a=-np.cumsum(ready[:,1:4],axis=1)
    x=np.broadcast_to(np.eye(3),(len(p),3,3))
    k=x[:,2]
    l=np.column_stack((np.cos(ready[:,0]),-np.sin(ready[:,0]),np.zeros(len(p))))
    v=np.cross(k,l)
    basis=[*x.transpose(1,0,2),l,v]
    for j in range(3):
        sn=np.sin(a[:,j,None])
        cs=np.cos(a[:,j,None])
        basis.extend([v*cs+k*sn,k*cs-v*sn])
    b=basis[-1]
    sn=np.sin(ready[:,4,None])
    cs=np.cos(ready[:,4,None])
    basis.extend([l*cs+b*sn,b*cs-l*sn])
    pos,normal=[np.sum(p[:,i:31:2,None]*np.stack(basis,axis=1),axis=1) for i in (5,6)]
    t=p[:,108,None]
    x,y,z=normal.T
    h=np.hypot(x,z)
    normal=np.cos(t)*normal+np.sin(t)*np.column_stack((-x*y/h,h,-z*y/h))
    return pos,normal


def initial(params,offset):
    """Nominal displacement in observed counts. Require an unexcited source."""
    p=np.atleast_2d(params).copy()
    if (p.shape[1]!=192 or np.any(p[:,106:108]) or np.any(p[:,110:115])
            or np.any(p[:,124:128]) or np.any(p[:,[131,132,136,137]])):
        raise ValueError("expected initial stationary lanes")
    origin,normal=pose(p)
    np.testing.assert_allclose(normal,p[:,121:124],atol=1.e-11,rtol=0.)
    change=np.broadcast_to(offset,(len(p),3))
    if not np.isfinite(change).all() or (np.abs(change)>34.).any():
        raise ValueError("invalid observed origin")
    moved=p.copy()
    moved[:,1:4]+=change*c.STEP
    after,n=pose(moved)
    p[:,111:114]=change
    p[:,[39,48,57]]=1.
    p[:,124:127]=after-origin
    p[:,127]=p[:,126]
    active=(change!=0).any(1)
    p[active,121:124]=n[active]
    return p


class OffsetReplay(sim.replay.Replay):
    def __init__(self,params,offset):
        p=initial(params,offset)
        self._court=c.Court(p)
        self.size=len(p)
        self.start=self._court.start.copy()
        np.testing.assert_allclose(self.start[:,2:5],offset,rtol=0,atol=1.e-10)


class Court(sim.Court):
    """After a settled start, send offsets from that position, keeping the world fixed."""
    def __init__(self,params,kernels,reference,after_reversal=False):
        p=np.atleast_2d(params)
        self.size=len(p)
        self.neutral=np.broadcast_to(np.asarray(reference,dtype=float),(len(p),3))
        if (not np.isfinite(self.neutral).all() or (np.abs(self.neutral)>24).any()
                or np.any(np.rint(self.neutral)!=self.neutral)):
            raise ValueError("invalid neutral reference")
        self.body=sim.Actuator(np.broadcast_to(kernels,(len(p),3,3,11)))
        if after_reversal:
            self.body.opening[:]=False
        self.offset=self.neutral*self.body.kernels[:,0,:,-1]
        self.world=OffsetReplay(p,self.offset)
        self.start=self.world.start.copy()
        self.start[:,2:5]=0.

    def advance(self,u,*,dense=False):
        v=np.asarray(u,dtype=float)
        if (v.ndim!=3 or len(v)!=self.size or v.shape[2]!=5 or not v.shape[1]
              or np.any(v[:,:,[0,4]]) or not np.isfinite(v).all()
              or (abs(v[:,:,1:4]+self.neutral[:,None])>34.).any()):
            raise ValueError("invalid absolute simulated reference")
        y=np.stack([self.body.issue(a[:,1:4]) for a in v.transpose(1,0,2)],axis=1)
        result=self.world.play(y+self.offset[:,None])
        result[:,:,:,2:5]-=self.offset[:,None,None]
        if dense:
            return result
        final=result[:,:,-1].copy()
        final[:,:,c.LIFT:c.APPARENT+1]=result[:,:,:,c.LIFT:c.APPARENT+1].sum(axis=2)
        return final


def shifts():
    axes=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,1],[0,1,1],[1,0,1],[1,1,0],
                   [1,0,-1],[1,-1,0],[0,1,-1],[1,-1,-1],[1,1,-1],[1,-1,1]])
    return np.vstack([np.zeros(3,dtype=int),*[u*axes for u in (-24,-16,-8,8,16,24)]])


def follow(commands,neutral,end):
    # No return-to-zero motion at expiry. Track the archived relative reference
    # while always retaining room for braking from the applied new position.
    n=len(commands)
    ref=np.zeros((n,3))
    rate=ref.copy()
    out=np.zeros_like(commands,dtype=float)
    for j,want in enumerate(commands.transpose(1,0,2)):
        step=rates.bound(want[:,1:4]-ref,neutral+ref,rate)
        rate=np.where((end>j)[:,None],step,0.)
        ref+=rate
        out[:,j,1:4]=ref
    return out
