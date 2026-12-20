"""CL664. Triangulate the wrist exposure between consecutive fixed-camera exposures."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import optical_exchange as prior
from .optical_exchange import start,panel,worker,fit,digest,scatter,warm

ROOT = Path('artifacts/cl664_middle_wrist')
wrist = start.wrist
vision = wrist.vision


def pair(a,b,c):
    if a is None or b is None or c is None:
        return None
    return vision.intersect(.5*(a+c),b)


class Centered(wrist.Cameras):
    omit = False

    def observe(self,world,history,images,views):
        t = self.tick
        assert world is self.world and not t%2 and self.role=='aligned'
        images.update(t.to_bytes(4,'little'))
        detection = self.capture(world.rgb(),'left',t)
        if detection is not None and not (self.omit and not t):
            self.left[t] = vision.ray(world._lenses['left'],detection)
        if not t:
            views.append('pending')
            return None
        point = pair(self.left.get(t-2),self.wrist.get(t-1) if t!=2 or not self.omit else None,self.left.get(t))
        history.append(point)
        views.append('missing' if point is None else 'both')
        if point is None:
            return None
        # A position after a gap has no difference. Only a real difference
        # between successive velocity estimates can indicate a reversal.
        velocity = 30*(point-history[-2]) if len(history)>1 and history[-2] is not None else np.zeros(3)
        return np.r_[point,velocity]


class Clock:
    def __init__(self,flight):
        self.flight = flight
        self.previous = None

    def update(self,tick,x,plane):
        if x is None:
            return None
        assert tick>=3 and tick%2
        if self.previous is None or tick-self.previous!=2:
            self.flight.recent.clear()
        elif len(self.flight.recent)==1:
            self.flight.recent[0][1][5] = x[5]
        self.previous = tick
        return self.flight.update(tick-2,x,plane)


def build(bank,view,role,make,*args):
    step = prior.BASE(bank,view,role,make,*args)
    p = step.__self__.player
    p.flight = Clock(p.flight.flight)
    return step


def run(i):
    files = {ROOT/'PROTOCOL.md',panel.SCREEN,Path(panel.__file__),Path(__file__),Path(prior.__file__)}
    warm.drop.prior_map(files)
    bank = warm.warm(files)
    screen = worker._read(panel.SCREEN)
    assert screen['passed'] and all(digest(k)==v for k,v in screen['pins'].items())
    rigs = tuple(fit.adjusted(r,screen['delta']) for r in panel.RIGS)
    launch = scatter.run
    def left(slot,folder,roles,transform,extra):
        return launch(slot%4,folder,roles,transform,extra)
    with patch.object(start,'Range',prior.trial.camera),patch.object(wrist,'Cameras',Centered),patch.object(scatter,'run',left):
        for mode in ('normal','missing'):
            with patch.object(Centered,'omit',mode=='missing'):
                start.run(ROOT/mode,i,rigs,panel.condition,('carry',),lambda *a:build(bank,*a),tuple(files))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
