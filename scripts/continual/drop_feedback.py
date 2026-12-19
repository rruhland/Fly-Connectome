"""CL628. New first drops with an unannounced actuator mapping or nominal drive."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import drive_drop as prior
from .drive_drop import GRID,trial,start,worker,digest

ROOT = Path('artifacts/cl628_drop_feedback')
ROLES = ('aligned','adapt','fixed','scramble','ordinary','ordinary_adapt')
RIGS = (trial.rig((-.385,-.41,.53),56.,(3,-4,2),(5,-4,3),.985),
        trial.rig((.425,-.37,.575),52.,(-3,4,-3),(-4,5,4),1.025))
STRENGTH = np.array([[.77,1.21,.74,1.26,.73],[1.22,.79,1.24,.72,1.27],
                     [.74,.82,1.26,1.21,1.23],[1.26,1.19,.73,.81,.72]])


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    rig,k = divmod(i,2)
    side = (1-2*rig)*(2*k-1)
    release = ((side*(.0105,.0085)[rig],(-.007,.005)[k],(.249,.258)[rig^k]),
               (-side*(.038,.046)[rig],(.028,-.022)[k],(.011,-.012)[rig]))
    cfg = dict(damping=(1.24,.79)[k],paddle_mass=(1.13,1.205)[rig],
               mass=(1.018,.968)[k^rig],gain=(.956,.943)[rig],delay_steps=(4,3)[k^rig],
               drag=(1.092,.952)[k],friction=(.935,1.115)[rig])
    return ('high','shifted')[rig],side*(1.07,.89)[k],(release,(cfg,2))


class Scramble(prior.Adapter):
    def command(self,q,desired):
        assert self.aligned
        pred = .5*(self.candidates+self.previous)
        likelihood = 1./(1.+((pred-q)/(2.5*prior.UNIT))**2)
        self.prob *= np.roll(likelihood,1,axis=1)
        self.prob /= self.prob.sum(0)
        gain = GRID@self.prob
        request = prior.counts(desired,1./gain)
        self.previous = self.candidates
        self.candidates = self.candidates+prior.UNIT*prior.counts(request,GRID[:,None])
        return request,gain


def transform(i,survey,role,make,*args):
    assert role in ROLES
    if role=='aligned':
        return trial.transform(survey,role,make,*args)
    step = trial.transform(survey,'half',make,*args)
    assert not step.__self__.issued
    cls = Scramble if role=='scramble' else prior.Adapter
    mode = 'unchanged' if role in ('fixed','ordinary') else 'cold'
    layer = cls(mode,np.full((len(GRID),5),1./len(GRID)))
    gain = np.ones(5) if role.startswith('ordinary') else STRENGTH[i]
    return prior.Harness(step,layer,gain)


def run(i):
    sys.setrecursionlimit(6000)
    deps = (Path(__file__),ROOT/'PROTOCOL.md',*(Path(m.__file__) for m in
        (trial,prior,prior.bus,prior.bus.pulses,prior.bus.pulses.sensor,prior.job)))
    with patch.object(start,'Range',trial.camera):
        start.run(ROOT,i,RIGS,condition,ROLES,lambda *a:transform(i,*a),deps)


if __name__=='__main__':
    run(int(sys.argv[1]))
