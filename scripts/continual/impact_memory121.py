"""Fading histories, excited by sight and measured arm velocity. No body model."""
from math import exp,pi,cos,sin,tanh,isfinite
from . import face_lesson96 as core
from .face_lesson96 import dot,clip,avg,W,MODES


def poles():
    return tuple(exp(-d/30.)*complex(cos(2*pi*f/30.),sin(2*pi*f/30.))
                 for f,d in ((3.,3.5),(3.9,3.5),(4.8,3.5),(3.,5.),(4.8,5.)))


POLES=poles()


class Traces:
    def __init__(self):
        self.state=[0j]*5
        self.past=None

    def evolve(self,fresh,v,t,dq):
        pulse=0.
        if fresh:
            if self.past is None:
                pulse=max(0.,min(1.4,v))
            else:
                prev,then=self.past
                dt=t-then
                if .010<=dt<=.100:
                    pulse=max(0.,min(1.4,(v-prev+9.81*dt-.42)/1.55))
            self.past=v,t
        motor=clip((.5*dq[0]+.32*dq[1]+.18*dq[2])/7.)
        self.state=[a*r+(pulse if i<3 else motor) for i,(a,r) in
                    enumerate(zip(self.state,POLES,strict=True))]
        return [clip(b*(1. if i<3 else .35)) for i,c in enumerate(self.state)
                         for b in (c.real,c.imag)]


class Skill:
    def __init__(self,w,mode,old):
        self.w=list(map(float,w))
        if len(self.w)!=W or not all(map(isfinite,self.w)):
            raise ValueError("expected 48 finite rate weights")
        self.base=core.Skill(old,mode)

    def start(self):
        return Drive(self.w,self.base.start())

    def save(self):
        return self.base.save()


class Drive:
    def __init__(self,w,base):
        self.w=w
        self.prior=base
        self.errors=base.errors
        self.traces=Traces()

    def read(self,h,v,y,t,fresh,ref,u,q,dq):
        earlier=self.prior.read(h,v,y,t,fresh,ref,u,q,dq)
        z=self.traces.evolve(fresh,v,t,dq)
        m=self.prior.memory
        r=-1. if m.mode=="reverse" else 1.
        face=[clip(r*dot(m.weights[k:],self.prior.past[:-k])) for k in (2,4)]
        x=[clip((h-.065)/.10),clip(v/1.4),avg(ref)/20.,avg(u)/6.,*face,*z]
        return [a+18.*tanh(dot(x,self.w[k:k+16])/6.)
                for k,a in zip((0,16,32),earlier,strict=True)]
