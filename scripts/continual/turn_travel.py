"""Displacement after changing a target. Learn from completed encoder tapes."""
import numpy as np

from .opening_replay import arm, LEVER, trajectory


def windows(u):
    inc = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    last = 0
    for i,dy in enumerate(inc@LEVER):
        if abs(dy)>=.5:
            if last*dy<0:
                yield i,'turn',int(np.sign(dy))
            last = dy
        elif not inc[i:i+3].any() and inc[max(0,i-5):i].any():
            yield i,'hold',0


def inputs(du,dq,gap,i,h,state):
    def recent(a,n):
        return [a[i-k] if i>=k else np.zeros(3) for k in range(1,n+1)]
    parts = recent(du,3)+list(du[i:i+h])
    if state:
        parts += [gap[i]]+recent(dq,2)
    return np.stack(parts,axis=1)


class Correction:
    def __init__(self,h,state):
        self.h,self.state = h,state
        n = 3+h+3*state
        self.xx = np.tile(2*np.eye(n),(3,1,1))
        self.xy = np.zeros((3,n))

    def forecast(self,u,q,base):
        # u[i] is issued immediately after q[i]. Pad with initial rest.
        gap = np.vstack((np.zeros(3),u[:-1]))-q
        du,dq = [np.diff(a,axis=0,prepend=np.zeros((1,3))) for a in (u,q)]
        x = np.stack([inputs(du,dq,gap,i,self.h,self.state) for i in range(len(q)-self.h)])
        w = np.linalg.solve(self.xx,self.xy[...,None])[...,0]
        pred = np.einsum('ian,an->ia',x,w)
        target = q[self.h:]-q[:-self.h]-base
        self.xx += np.einsum('ian,iam->anm',x,x)
        self.xy += np.einsum('ian,ia->an',x,target)
        return base+pred


class Model:
    def __init__(self):
        self.first = arm.Profile().model
        self.full = arm.Profile().model
        self.w = self.full.w.copy()
        self.banks = {name:[Correction(h,state) for h in range(1,4)]
                      for name,state in [('commands',False),('state',True)]}

    def follow(self,u,q):
        if len(q)<4 or len(q)!=len(u) or np.any(q[0]):
            raise ValueError('Expected aligned commands and measurements starting at rest')
        def travel(w):
            p = np.vstack((np.zeros(3),trajectory(u[:-1],w)))
            return [p[h:]-p[:-h] for h in range(1,4)]
        forecasts = dict(frozen=travel(self.w),opening=travel(self.first.w),full=travel(self.full.w))
        for name,bank in self.banks.items():
            forecasts[name] = [m.forecast(u,q,b) for m,b in zip(bank,forecasts['frozen'],strict=True)]
        taps = np.zeros((3,8))
        active = 0
        for du,dq in zip(np.diff(u[:-1],axis=0,prepend=np.zeros((1,3))),np.diff(q,axis=0),strict=True):
            taps[:,1:] = taps[:,:-1].copy()
            taps[:,0] = du
            if taps.any():
                active += 1
                self.full.update(taps,dq)
                if active<=5:
                    self.first.update(taps,dq)
        return forecasts
