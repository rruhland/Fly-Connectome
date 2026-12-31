"""One feedback path for past target arrivals and the currently moving arm."""
from copy import deepcopy
from hashlib import sha256

import numpy as np

from . import rival_transit53 as vision, rival_glide59 as glide, rival_pressure_live as pressure


class Track:
    def __init__(self,prior,writes):
        self.map=deepcopy(prior)
        self.writes=writes
        self.clear()

    def clear(self):
        self.live=self.called=None

    def forecast(self,t,packet):
        key=self.live
        if key is None or t-self.called!=vision.K:
            return
        if len(key.samples)!=vision.K:
            raise ValueError("incorrect observation prefix")
        state=vision.glimpse(key.f,key.samples+[packet])
        if state is not None:
            return self.map.predict(state)

    def observe(self,t,packet,start=None,recover=False):
        if recover:
            self.clear()
        if start is not None:
            self.live=vision.Episode(self.map,start,self.writes)
            self.called=t
        if self.live is None:
            return
        if t-self.called>=46:
            self.clear()
            return
        self.live.read(packet)
        if self.live.target is not None:
            self.clear()

    def signature(self):
        source=self.map
        return dict(updates=source.n,digest=sha256(source.w.tobytes()+source.cov.tobytes()).hexdigest())


def motion(models,practice,limits,trial,ref,f,g):
    def library(target):
        z=pressure.origin(models.wide,target,ref,models.normal,trial["original"],trial["bridge"])
        w=practice.weight(target)
        return pressure.model.motor.transform(target,z,practice.direction*w),w
    return glide.create(library,None,limits,trial,ref,f,g)


def extend(base):
    """Fits between the ordinary feedback loop and the opening movement."""
    class Controller(base):
        def point(self):
            super().point()
            self.ordinary.flight.clear()
            self.inbound=None

        def support(self):
            if pressure.candidate(self.branch,self.move.trigger):
                return glide.Floor(self.optical,self.limits,self.previous_q)
            return super().support()

        def cue(self,t,ref,f):
            super().cue(t,ref,f)
            self.inbound=None
            if pressure.candidate(self.branch,self.move.trigger):
                self.inbound=(np.array(f),np.array(ref))

        def command(self,t,u):
            if self.inbound is not None and t-self.finish==vision.K:
                f,ref=self.inbound
                g=self.ordinary.flight.forecast(t,self.packet)
                if g is not None:
                    new=motion(self.models,self.practice,self.limits,self.current,ref,f,g)
                    if not np.array_equal(new[:vision.K],self.move.drive[:vision.K]):
                        raise ValueError("first commands changed")
                    self.current["shift"]=float((g[2]-f[2])*60)
                    self.current["revision"]=bool(not np.array_equal(new,self.move.drive))
                    self.move.drive=new
            return super().command(t,u)

        def step(self,receipt,x,q,ref,view):
            a=self.ordinary
            t=a.phase
            n=len(a.requests)
            u=super().step(receipt,x,q,ref,view)
            r=a.requests[-1] if a.requests else {}
            f=a.player.f if len(a.requests)>n else None
            a.flight.observe(t,x,start=f,recover=r.get("recovery")==t)
            return u
    return Controller
