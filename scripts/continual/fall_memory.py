"""CL500. Carry a learned vertical acceleration between optical streams."""
from collections import deque
import math
import numpy as np


class Fall:
    def __init__(self,prior=(),learn=True):
        self.samples = deque(prior,maxlen=31)
        self.learn = learn
        self.recent = []
        self.n = 0
        self.first = None

    @property
    def acceleration(self):
        return float(np.median(self.samples)) if self.samples else 0.

    def observe(self,tick,x):
        if x is None:
            return
        if self.recent:
            last,prev = self.recent[-1]
            if tick-last!=2 or x[5]-prev[5]>.65:
                self.recent.clear()
        self.recent = self.recent[-5:]+[(tick,np.array(x))]
        if len(self.recent)>=5 and self.learn:
            z = [v[2] for _,v in self.recent[-5:]]
            self.samples.append((z[4]-2*z[2]+z[0])*15**2)
            self.n += 1
            if self.first is None:
                self.first = tick,self.acceleration

    def update(self,tick,x,plane):
        self.observe(tick,x)
        if x is None or len(self.recent)<3:
            return None
        time = np.array([i-tick for i,_ in self.recent])/60.
        points = np.stack([y[:3] for _,y in self.recent])
        a = self.acceleration
        points[:,2] -= .5*a*time*time
        v,p = np.linalg.lstsq(np.column_stack([time,np.ones(len(time))]),points,rcond=None)[0]
        height = p[2]-plane
        disc = v[2]**2-2*a*height
        if disc<=0:
            return None
        speed = math.sqrt(disc)
        # The descending root has terminal velocity -speed.
        if v[2]<0:
            dt = 2*height/(speed-v[2])
        elif a<0:
            dt = -(v[2]+speed)/a
        else:
            return None
        if dt<=0 or dt>.75:
            return None
        return tick+60*dt,p[:2]+dt*v[:2],np.r_[v[:2],-speed]


def fit(games):
    model = Fall()
    for g in games:
        for p in g['points']:
            model.recent.clear()
            for t,(_,x,*_) in enumerate(p['obs'][::2]):
                model.observe(2*t,x)
    return model
