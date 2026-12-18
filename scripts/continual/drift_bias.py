"""CL552. Adapt the incoming velocity cue using subsequent observed drift."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from .recent_table import views, split, job, reflex, prior

ROOT = Path('artifacts/cl552_drift_bias')
ROLES = ('carry','baseline','reverse','hold')
RIGS = (views.RigChange((-.37,-.29,.59),54.,(2,-1,3),(4,-4,2),1.04),
        views.RigChange((.32,-.38,.62),52.,(-3,2,5),(-4,6,-2),.98))
RELEASES = (((-.008,-.005,.248),(.038,.014,.015)),((.008,.005,.231),(-.038,-.014,-.012)))
CONDITIONS = (
    dict(gain=.968,mass=1.013,paddle_mass=1.12,delay_steps=1,friction=1.03,damping=.964,drag=.92),
    dict(gain=.91,mass=1.04,paddle_mass=1.22,delay_steps=4,friction=.89,damping=1.12,drag=1.13))


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    return RELEASES[i%2],(CONDITIONS[i//2],2)


class Drift:
    """Estimate a mean disturbance at the input to lateral feedback."""
    def __init__(self,sign):
        self.last = None
        self.bias = np.zeros(3)
        self.sign = sign
        self.n = 0

    def read(self,t,deadline,velocity,axis):
        across = velocity-axis*(axis@velocity)
        if self.last is not None and t>self.last and deadline>self.last+5:
            # After a change of flight, residual velocity plus the command
            # equivalent of the previous compensation estimates total bias.
            observation = across+self.sign*self.bias
            self.n += 1
            self.bias += (observation-self.bias)/(2+self.n)
            self.bias *= min(1.,.08/max(1.e-9,np.linalg.norm(self.bias)))
        self.last = deadline
        return self.sign*self.bias


class Player(reflex.Player):
    def update(self,observed):
        super().update(observed)
        self.cue += self.drift.read(self.tick,self.deadline,observed[2],self.axis)


def transform(role,make,*args):
    if role=='hold':
        return make(role,*args)
    if role=='baseline':
        return split.transform('split',make,*args)
    step = make('online',*args)
    bus = step.__self__
    old = bus.player
    with np.load(split.DATA) as z:
        effect = split.fit(z,'split')
    bus.player = Player(old.arm,bus.limits,old.model,effect,old.learn)
    bus.player.flight = prior.job.Exposure(bus.player.flight)
    bus.player.drift = Drift(1 if role=='carry' else -1)
    return step


def run(i):
    with patch.dict(views.RIGS,dict(zip(('high','shifted'),RIGS))),patch.object(prior,'condition',condition):
        job.run(i,ROOT,ROLES,transform,(Path(__file__),Path(views.__file__),Path(split.__file__),
                Path(reflex.__file__),split.DATA))


if __name__=='__main__':
    run(int(sys.argv[1]))
