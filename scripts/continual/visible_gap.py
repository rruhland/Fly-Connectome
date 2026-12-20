"""CL665. Keep a new fixed-camera detection distinct from a binocular measurement."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import middle_wrist as center
from .middle_wrist import warm,vision,wrist,panel,prior,worker,digest

ROOT = Path('artifacts/cl665_visible_gap')
ROLES = ('keep','use')


class Cameras(center.Centered):
    def capture(self,frames,stream,t):
        self.detection = super().capture(frames,stream,t)
        return self.detection

    def observe(self,world,history,images,views):
        x = super().observe(world,history,images,views)
        if x is not None:
            self.established = True
            return np.r_[x,0.]
        if not getattr(self,'established',False) or self.detection is None:
            return None
        # The current external frame was already captured to interpolate stereo.
        single,_ = vision.estimate(world._lenses['left'],self.detection,{},self.tick,'outside')
        if single is None:
            return None
        views[-1] = 'outside'
        return np.r_[single,np.zeros(3),1.]


class Clock:
    def __init__(self,flight,role):
        self.center = center.Clock(flight)
        self.role = role
        self.last = None
        self.started = False

    def update(self,tick,x,plane):
        if x is None:
            return None
        a = np.asarray(x)
        if a.shape!=(7,) or a[6] not in (0,1):
            raise ValueError('Missing public camera tag')
        mono = bool(a[6])
        if self.last is None or mono!=self.last[1]:
            self.center.previous = None
        packet = a[:6].copy()
        if mono and self.center.previous is not None:
            packet[3:] = 30*(packet[:3]-self.last[0])
        self.last = packet[:3],mono
        if mono and (not self.started or self.role=='keep'):
            return None
        # Mono is one cycle more recent. Pass its actual exposure to the fitter.
        if mono:
            if self.center.previous is None or tick-self.center.previous!=2:
                self.center.flight.recent.clear()
            elif len(self.center.flight.recent)==1:
                self.center.flight.recent[0][1][5] = packet[5]
            self.center.previous = tick
            return self.center.flight.update(tick-1,packet,plane)
        result = self.center.update(tick,packet,plane)
        self.started |= result is not None
        return result


def build(bank,view,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    step = prior.BASE(bank,view,'carry',make,*args)
    p = step.__self__.player
    p.flight = Clock(p.flight.flight,role)
    return step


def run(i):
    launch = center.start.run
    def start(folder,slot,rigs,condition,roles,transform,files):
        return launch(folder,slot,rigs,condition,ROLES,transform,(*files,Path(__file__)))
    with patch.multiple(center,ROOT=ROOT,Centered=Cameras,build=build),patch.object(center.start,'run',start):
        center.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
