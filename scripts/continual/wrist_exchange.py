"""CL524. Capture the paired wrist and encoder before command calculation."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import clock_transfer as prior,guarded_exposure as guard
from .clock_transfer import scatter
from .scatter import study,delayed

ROOT = Path('artifacts/cl524_wrist_exchange')
ROLES = ('online',)
clock = guard.shadow.clock
sensor = study.snapshot.drop_bus.pulses.sensor
vision = study.vision.vision


class Cameras(study.vision.Cameras):
    def wrap(self,actor):
        def step(x,q):
            if self.tick%2:
                ball = self.capture(self.world.rgb(),'wrist',self.tick)
                if ball is not None:
                    self.wrist[self.tick] = vision.ray(self.world._wrist.at(sensor.encoder(q)),ball)
            self.tick += 1
            return actor.step(x,q)
        return step

    def observe(self,world,history,images,views):
        t = self.tick
        assert world is self.world and not t%2 and self.role=='aligned'
        images.update(t.to_bytes(4,'little'))
        self.left[t] = self.capture(world.rgb(),'left',t)
        if not t:
            views.append('pending')
            return None
        pos,mode = vision.estimate(world._lenses['left'],self.left[t-2],self.wrist,t-2,self.role)
        views.append(mode)
        history.append(pos)
        if len(history)<2 or pos is None or history[-2] is None:
            return None
        return np.r_[pos,(pos-history[-2])*30]


class Earlier(delayed.Deferred):
    def __init__(self,step):
        super().__init__(step)
        self.expiry = guard.guard.Expiry(0)
        self.stop = None

    def step(self,x,q):
        t = self.tick
        if x is not None:
            if t<4 or t%2:
                raise ValueError('Unexpected delivery')
            stamp = clock(t-4)
            self.expiry.check(stamp+60_000_000,stamp)
        if not self.expiry.check(clock(t),None):
            if self.stop is None:
                self.stop = t
            self.tick += 1
            return np.zeros(5)
        if t%2:
            self.reading = q.copy()
        return super().step(x,self.reading if t else q)


def run(slot,folder=ROOT,roles=ROLES,transform=prior.transform,extra=()):
    setup = prior.condition(slot)
    with patch.object(scatter,'condition',lambda _:setup),patch.object(
            delayed,'Deferred',Earlier),patch.object(study.vision,'Cameras',Cameras):
        scatter.run(slot//2*4+slot%2,folder,roles,transform,
            (Path(__file__),Path(prior.__file__),Path(prior.job.__file__),Path(guard.__file__),
             Path(guard.shadow.__file__),Path(guard.guard.__file__),Path(prior.job.visible_returns.__file__),*extra))


if __name__=='__main__':
    run(int(sys.argv[1]))
