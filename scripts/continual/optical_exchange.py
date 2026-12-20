"""CL662. Supply the incoming cue from a trajectory predictor trained at the table."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import interleaved_play as warm, optical_motion as model
from .shared_moments import panel,worker,digest,fit,trial,start,scatter

ROOT = Path('artifacts/cl662_optical_exchange')
ROLES = ('learned','constant','ballistic','frozen')
BASE = warm.drop.build
DATA = model.ROOT/'results.json'


def weights():
    d = worker._read(DATA)
    assert d['passed'] and all(digest(k)==v for k,v in d['pins'].items())
    return np.array(d['coefficients'])


class Incoming:
    def __init__(self,coeff):
        self.coeff = coeff
        self.recent = []

    def update(self,tick,x,plane):
        if x is None:
            return None
        if self.recent:
            last,prev = self.recent[-1]
            if tick-last!=2 or x[5]-prev[5]>.65:
                self.recent.clear()
        self.recent = self.recent[-5:]+[(tick,np.array(x))]
        if len(self.recent)<3:
            return None
        obs = np.stack([v[:3] for _,v in self.recent])
        if self.coeff is None:
            pred = obs[-1]+np.arange(model.H+1)[:,None]*model.secant(obs)
        else:
            pred = model.path(obs,self.coeff)
        value = model.crossing(pred,plane)
        if value is None:
            return None
        dt,xy,v = value
        return tick+60*dt,xy,v


def build(bank,view,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    step = BASE(bank,view,'frozen' if role=='frozen' else 'carry',make,*args)
    if role!='ballistic':
        step.__self__.player.flight.flight = Incoming(None if role=='constant' else weights())
    return step


def run(i):
    files = {ROOT/'PROTOCOL.md',DATA,panel.SCREEN,Path(model.__file__),Path(__file__),
             Path(panel.__file__),Path(panel.late_range.__file__),Path(trial.__file__)}
    warm.drop.prior_map(files)
    bank = warm.warm(files)
    screen = worker._read(panel.SCREEN)
    assert screen['passed'] and all(digest(k)==v for k,v in screen['pins'].items())
    rigs = tuple(fit.adjusted(r,screen['delta']) for r in panel.RIGS)
    launch = scatter.run
    def left(slot,folder,roles,transform,extra):
        return launch(slot%4,folder,roles,transform,extra)
    def camera(role):
        return trial.camera(role if role=='ballistic' else 'raw')
    with patch.object(start,'Range',camera),patch.object(scatter,'run',left):
        args = (i,rigs,panel.condition,ROLES,lambda *a:build(bank,*a),tuple(files))
        start.run(ROOT/'normal',*args)
        with patch.object(start.wrist.vision,'estimate',panel.late_range.delay):
            start.run(ROOT/'missing',*args)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
