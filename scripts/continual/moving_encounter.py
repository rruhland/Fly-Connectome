"""CL538. Feed current gripper pose and estimated relative motion to CL448."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import encounter_clock as clock,wrist_exchange as job

ROOT = Path('artifacts/cl538_moving_encounter')
ROLES = ('moving','still')


class Face:
    def __init__(self,arm,motion):
        self.arm,self.motion = arm,motion
        self.current = None
        self.track,self.recent,self.uses = [],[],[]

    def body(self,q):
        self.previous = self.current
        self.current = self.arm.pose(job.sensor.encoder(q))[0]

    def update(self,tick,x,unused):
        if x is None:
            return None
        assert tick%2 and tick>=3
        stamp = tick-3
        x = np.asarray(x)
        if self.track and stamp-self.track[-1][0]>2:
            self.track.clear()
        self.track = self.track[-2:]+[(stamp,x)]
        if self.recent:
            last,prev = self.recent[-1]
            if stamp-last>3 or x[5]-prev[5]>.65:
                self.recent.clear()
        self.recent = self.recent[-5:]+[(stamp,x)]
        if len(self.recent)<3:
            return None
        time = np.array([i-stamp for i,_ in self.recent])/60.
        points = np.stack([y[:3] for _,y in self.recent])-.5*time[:,None]**2*clock.G
        v,p = np.linalg.lstsq(np.column_stack([time,np.ones(len(time))]),points,rcond=None)[0]
        candidate = None
        if len(self.track)==3 and self.previous is not None:
            candidate = clock.predict(tick+1,self.track,self.current,self.previous,2,1)
        if candidate is not None:
            dt = (4+candidate[self.motion])/60
            self.uses.append(tick+1)
        else:
            n = self.current[3:]
            a,b,c = -clock.G@n,v@n,(p-self.current[:3])@n-.026
            if a<=0 or b*b+2*a*c<=0:
                return None
            dt = (b+np.sqrt(b*b+2*a*c))/a
        if dt<=0 or dt>.75:
            return None
        return stamp+60*dt,p[:2]+dt*v[:2],v+dt*clock.G


class Sampled(job.Earlier):
    def step(self,x,q):
        if self.tick and not self.tick%2 and self.stop is None:
            self.motor.__self__.player.flight.body(self.reading)
        return super().step(x,q)


def transform(role,make,*args):
    assert role in ROLES
    bus = make('online',*args).__self__
    bus.player.flight = Face(bus.player.arm,role)
    return bus.step


if __name__=='__main__':
    with patch.object(job,'Earlier',Sampled):
        job.run(int(sys.argv[1]),ROOT,ROLES,transform,(Path(__file__),Path(clock.__file__)))
