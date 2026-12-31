"""Direct pitch rates informed by a continuously updated motor forecast."""
from collections import deque
import math

import numpy as np
from . import motor_phase112 as movement,face_lesson96 as face
from .face_lesson96 import clip,dot,avg

MODES=("carry","reset","frozen","reverse","cold")
W=48


def context(h,v,ref,rate,q,dq,pred):
    # Time of flight relative to the visible face, without knowledge of
    # camera age, calibration pose, gravity variation or moving-blade dynamics.
    future=clip(((v+math.hypot(v,math.sqrt(19.62*max(0.,h-.026))))/9.81-.13)/.10)
    z=clip((h-.065)/.10)
    s=clip(v/1.4)
    mean=clip(avg(pred)/5.)
    difference=clip((avg(pred)-avg(dq))/5.)
    return [1.,future,z,s,abs(s),avg(ref)/20.,avg(rate)/6.,clip((avg(ref)-avg(q))/14.),
            mean,difference,mean*future,difference*future,mean*s,difference*s,
            clip((pred[0]-pred[2])/5.),clip((2.*pred[1]-pred[2]-pred[0])/8.)]


class Skill:
    """No trial counter or offers from other players."""
    def __init__(self,w,mode,old,prior):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode=mode
        self.w=list(map(float,w))
        if len(self.w)!=W or not all(map(math.isfinite,self.w)):
            raise ValueError("expected finite motor weights")
        self.old=face.Skill(old,"frozen")
        self.table=movement.Update(np.zeros_like(prior) if mode=="cold" else prior)
        if self.table.w.shape!=(3,movement.WIDTH):
            raise ValueError("missing rotary features")
        self.book=movement.Update(self.table.w)

    def save(self):
        return [*self.book.w[:,:3].ravel().tolist(),self.book.n]

    def start(self):
        if self.mode=="reset":
            self.book=movement.Update(self.table.w)
        return Drive(self)


class Drive:
    def __init__(self,skill):
        self.base=skill.old.start()
        self.skill=skill
        self.trace=movement.Sense()
        self.pending=deque()
        self.previous=None
        self.errors=[]

    def forecast(self,when,q,ref):
        skill=self.skill
        x,_=self.trace.read(when,q,ref)
        q=self.trace.last[1]
        while self.pending and when-self.pending[0][0]>=movement.LO:
            stamp,pose,history,pred=self.pending.popleft()
            dt=when-stamp
            if dt<=movement.HI:
                y=(q-pose)/(dt*movement.HZ)
                self.errors.append((y-pred).tolist())
                if skill.mode!="frozen":
                    skill.book.learn(history,y)
        estimate=skill.book.predict(x)
        if skill.mode=="reverse":
            estimate=2.*skill.table.predict(x)-estimate
        self.pending.append((when,q,x,estimate))
        self.previous=when
        return estimate

    def read(self,h,v,y,stamp,fresh,ref,rate,q,dq,*,when=None):
        inherited=self.base.read(h,v,y,stamp,fresh,ref,rate,q,dq)
        if when is None:
            when=0. if self.previous is None else self.previous+1./movement.HZ
        pred=self.forecast(when,q,ref)
        x=context(h,v,ref,rate,q,dq,pred)
        w=self.skill.w
        return [prior+14.*math.tanh(dot(x,w[k:k+16])/6.) for prior,k in
                zip(inherited,(0,16,32),strict=True)]
