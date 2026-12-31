"""CL2101. Read out a measured joint target once from the current public prefix."""
from dataclasses import dataclass
import numpy as np

from . import rally_pressure01_distill as prior,rally_pressure01_motion as motor
from .rally_pressure01_distill import fit,live


@dataclass
class Student:
    x:np.ndarray
    z:np.ndarray
    cost:np.ndarray
    support:np.ndarray
    pace:np.ndarray

    def read(self,x,side):
        a=(self.x-x)/fit.WIDTH
        d=np.einsum("ij,ij->i",a,a)
        j=np.argpartition(d,119)[:120]
        b=np.column_stack((np.ones(len(j)),a[j]))
        r=d[j]
        near=j[np.argmin(r)]
        w=np.exp(-2.35*(r-r.min())/max(.42,np.median(r)))/(1.+self.cost[j]/18.)
        angle=np.linalg.norm(self.z[j,:5]-self.z[near,:5],axis=1)
        w*=np.exp(-1.7*angle**2)
        reg=np.diag([0.]+[.036]*6+[.22]*5)
        h=np.linalg.solve(b.T@(b*w[:,None])+reg,np.eye(12)[0])
        coef=w*(b@h)
        goal=fit.convert((coef/coef.sum())@self.z[j],side)
        w/=w.sum()
        return dict(goal=goal,d=r.min(),cost=w@self.cost[j],pace=w@self.pace[j],
                    support=w@self.support[j],spread=w@angle)


def warning(body,maps,s,mode):
    k=s["k"]
    risk,f=live.pulse(body,maps[k],s)
    if k==4:
        if mode!="early":
            return None
        debt=np.linalg.norm(s["lag"][1:3])
        # Inspect a loaded arm even with an ambiguous first error signal.
        if f[1]>1.12 and debt>.20 and np.linalg.norm(risk)>.025:
            risk=risk.copy()*3.
    if fit.trigger(s,risk,f):
        return risk,f
    return None


class Stroke:
    def __init__(self,body,maps,student,limits,lag,forecast,mode):
        self.body,self.maps,self.student=body,maps,student
        self.limits,self.lag,self.forecast=limits,lag,np.array(forecast)
        self.mode=mode
        self.q,self.ref,self.x=[],[],[]
        self.info=None
        self.t=0

    def decision(self,s,risk,f):
        lookup=fit.canonical if self.mode=="ordinary" else prior.inertial
        a,side=lookup(s,f)
        readout=self.student.read(a,side)
        moving=np.linalg.norm(s["rate"])+np.linalg.norm(s["dq"])
        t=f[2]*60.+readout["goal"][10]-s["k"]
        return dict(at=s["k"],risk=risk,f=f,x=a,side=side,moving=moving,t=t,**readout)

    def step(self,x,q,ref,original):
        k=self.t
        self.t+=1
        if self.info is None:
            self.q.append(np.array(q[:5]))
            self.ref.append(np.array(ref[:5]))
            self.x.append(x)
            if k in self.maps:
                s=live.eye.read(self.body,self.forecast,self.x,self.q,self.ref,k)
                signal=warning(self.body,self.maps,s,self.mode)
                if signal is not None:
                    self.info=self.decision(s,*signal)
                    if self.info is not None:
                        self.tail=motor.rates(self.info["goal"],self.info["f"],k,
                            self.ref[k],self.previous,self.limits,self.lag)
        if self.info is None:
            self.previous=np.array(original[:5])
            return self.previous
        return self.tail[k-self.info["at"]]
