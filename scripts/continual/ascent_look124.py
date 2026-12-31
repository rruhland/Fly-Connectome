"""CL2124. A single early ascent warning and two smooth changes to the held joint rates."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import rival_arc72 as arc

ROOT = Path("artifacts/cl2124_ascent_look")


@dataclass(frozen=True)
class Alert:
    at: int
    end: float
    side: float
    height: float
    radius: float
    x: float
    net: float

    @property
    def active(self):
        return self.height>.045 and self.radius>.065 and self.end-self.at>=7.


def read(drive,k,packet):
    f = arc.prior.second(k,packet)
    if f is None or not 1.08<f[1]<1.55:
        return None
    meet = arc.encounter(drive.body,drive.shift,drive.measured,f,k)
    if meet is None:
        return None
    t,delta,_,_,net,_ = meet
    return Alert(k,float(t),1. if f[0]>=0 else -1.,float(delta[2]),float(np.linalg.norm(delta)),
                 float(f[0]),float(net))


def basis(alert,n):
    t = np.arange(n)+.5-alert.at
    x = np.clip(t/(alert.end-alert.at),0.,1.)
    first = np.sin(np.pi*x)**2
    tail = np.clip((t-(alert.end-alert.at))/6.,0.,1.)
    end = np.sin(.5*np.pi*x)**2*np.cos(.5*np.pi*tail)**2
    shape = np.stack([first,end],axis=1)
    shape[(t<=0.)|(tail>=1.)] = 0.
    return shape


def pulse(tape,alert,coeff):
    if alert is None or not alert.active:
        return tape
    y = np.asarray(coeff)
    delta = basis(alert,len(tape))@y.reshape(*y.shape[:-1],2,5)
    return np.clip(tape+delta*[alert.side,1.,1.,1.,alert.side],-.8,.8)


class Read:
    def __init__(self):
        self.at = self.alert = None

    def observe(self,drive,k,packet):
        if self.at is None and packet is not None and packet[5]>0.:
            self.at = k+4
        if self.at==k:
            self.alert = read(drive,k,packet)
            return self.alert
        return None
