"""Keep an independent short lateral track through reversals in height."""
from collections import deque

import numpy as np


class Track:
    def __init__(self,delay):
        if not .015<=delay<=.085:
            raise ValueError('Invalid delay estimate')
        self.delay = delay
        self.now = self.stamp = -np.inf
        self.points = deque(maxlen=4)
        self.last = None

    def observe(self,obs):
        now = obs['now']
        if not np.isfinite(now) or now<=self.now:
            raise ValueError('Unordered observations')
        self.now = now
        for m in obs['samples']:
            if m is None:
                continue
            t,y = m['t']-.5,m['y']
            if not np.isfinite([t,y]).all() or t>now+1.e-9 or t<=self.stamp:
                raise ValueError('Invalid observation')
            if t-self.stamp>.085:
                self.points.clear()
            self.points.append((t,y))
            self.stamp = t
        if not obs['allowed']:
            return {}
        est = {}
        if self.last and now-self.last[0]<=.085:
            est['recent'] = self.last[1]+(.1+now-self.last[0])*self.last[2]
        if obs['shaft']:
            v = obs['shaft']
            self.last = now,v['raw_y'],v['raw_vy']
            val = v['raw_y']+.1*v['raw_vy']
            return dict(raw=val,recent=val,hold=val,track=val)
        if now-self.stamp>.085:
            return est
        est['hold'] = self.points[-1][1]
        if len(self.points)>=3 and self.stamp-self.points[0][0]<=.160+1.e-9:
            t,y = np.array(self.points).T
            dt = t-t.mean()
            slope = dt@y/(dt@dt)
            est['track'] = float(y.mean()+slope*(now+.1+self.delay-t.mean()))
        return est
