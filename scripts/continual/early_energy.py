"""CL1210. Earliest rebound estimates with a calibrated image clock."""
from math import sqrt


class Rising:
    def __init__(self,gravity,delay):
        self.g = gravity
        self.delay = delay
        self.last = None
        self.best = None
        self.count = 0

    def observe(self,now,sample,deadline):
        if not sample:
            return None
        prev,self.last = self.last,sample
        if sample['t']>now+1e-8:
            raise ValueError('Future observation')
        if prev is None or deadline is None or deadline>now:
            return None
        dt = sample['t']-prev['t']
        if not 0<dt<=.085:
            return None
        speed = (sample['z']-prev['z'])/dt
        if speed<=0:
            return None
        def estimate(slope):
            v = slope-self.g*dt/2
            square = v*v+2*self.g*(sample['z']-.026)
            if square<=0:
                return None
            rise = sqrt(square)
            return dict(at=now,time=sample['t']-self.delay+(v+rise)/self.g,rise=rise)
        answer = estimate(speed)
        if not answer or answer['time']<=now:
            return None
        self.count += 1
        if not self.best or answer['rise']>self.best['rise']:
            self.best = answer
        return dict(pair=answer,frame=estimate(sample['vz']),peak=self.best,count=self.count)
