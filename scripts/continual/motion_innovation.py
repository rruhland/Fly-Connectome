"""CL667. Learn shifts in curvature from new evidence within a movement."""
from pathlib import Path
from unittest.mock import patch
from functools import lru_cache
import sys
import numpy as np
from . import visible_gap as stream,motion_frame as frame
from .visible_gap import warm,prior,center,panel,wrist,worker,digest

ROOT = Path('artifacts/cl667_motion_innovation')
DATA = frame.ROOT/'results.json'
ROLES = ('aligned','online','static','reverse','cold','ballistic')


def condition(i):
    tag,angle,(release,(settings,lag)) = panel.condition(i)
    side = i%2*2-1
    cfg = dict(settings,gravity=(.78,1.22)[i//2],paddle_mass=1.16,drag=(1.14,.88)[i%2],gain=.958)
    return tag,angle,(((0.,-.002,.269),(side*.039,.016,-.014)),(cfg,lag))


@lru_cache(None)
def contrast(n):
    # Append an observation to a line fit. The residual is orthogonal
    # to all prior within-window residuals for independent image noise.
    t = np.arange(n)/30
    a = np.column_stack((np.ones(n),t))
    w = np.r_[-a[-1]@np.linalg.pinv(a[:-1]),1.]
    return w/(w@(.5*t*t))


class Motion(frame.Frame):
    def __init__(self,weights,role):
        super().__init__(weights)
        self.role = role
        self.precision = (1/12**2 if role=='cold' else 1/2**2)
        self.rhs = 0.
        self.trace = []

    def curve(self,x):
        n = len(x)
        a = super().curve(x) if self.role!='cold' else np.zeros(3)
        w = contrast(n)
        noise = .002**2*(w@w)
        delta = float(w@x[:,2]-a[2])
        if self.role!='static':
            sign = -1. if self.role=='reverse' else 1.
            error = sign*delta-self.rhs/self.precision
            strength = 1./(noise*(1.+error**2/(9*(noise+1./self.precision))))
            self.rhs += strength*sign*delta
            self.precision += strength
        correction = self.rhs/self.precision
        self.trace.append((self.recent[-1][0],delta,correction))
        a[2] += correction
        return a


def weights():
    data = worker._read(DATA)
    assert data['passed'] and all(digest(p)==v for p,v in data['pins'].items())
    return np.array(data['symmetric'])


def build(bank,view,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    if role=='aligned':
        return prior.trial.transform(view,role,make,*args)
    step = prior.BASE(bank,view,'carry',make,*args)
    p = step.__self__.player
    flight = p.flight.flight if role=='ballistic' else Motion(weights(),role)
    p.flight = stream.Clock(flight,'keep')
    return step


def run(i):
    files = {ROOT/'PROTOCOL.md',panel.SCREEN,DATA,Path(__file__)}
    files.update(Path(m.__file__) for m in (panel,prior,stream,frame,center,prior.trial,prior.trial.panel.job.source))
    warm.drop.prior_map(files)
    bank = warm.warm(files)
    screen = worker._read(panel.SCREEN)
    assert screen['passed'] and all(digest(k)==v for k,v in screen['pins'].items())
    rigs = tuple(center.fit.adjusted(r,screen['delta']) for r in panel.RIGS)
    launch = center.scatter.run
    def left(slot,folder,roles,transform,extra):
        return launch(slot%4,folder,roles,transform,extra)
    with (patch.object(center.start,'Range',prior.trial.camera),patch.object(wrist,'Cameras',stream.Cameras),
          patch.object(center.scatter,'run',left)):
        center.start.run(ROOT,i,rigs,condition,ROLES,lambda *a:build(bank,*a),tuple(files))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
