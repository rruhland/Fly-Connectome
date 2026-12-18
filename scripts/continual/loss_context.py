"""CL572. Blend an interaction memory with one public observation using surprise."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
from . import passive_loss as setup
from .passive_loss import prior,source,base

ROOT = Path('artifacts/cl572_loss_context')
ROLES = ('mixture','table','half','reverse')
PILOT = (0,3,4,7)


@lru_cache(maxsize=1)
def spread():
    with np.load(source.split.DATA) as z:
        x,y = source.split.relative(z)
    v = y/x
    return float(1.4826*np.median(abs(v-np.median(v))))


def blend(role,prior_e,estimate,scale):
    if role not in ROLES or scale<=0:
        raise ValueError(role)
    diff = estimate-prior_e
    relative = .55*np.exp(-.5*(diff/scale)**2)/(scale*np.sqrt(2*np.pi))
    weight = 1/(1+relative)
    alpha = dict(mixture=weight,table=0.,half=.5,reverse=-weight)[role]
    return float(np.clip(prior_e+alpha*diff,.45,1.)),float(alpha)


class Context:
    def __init__(self,step,role):
        self.player = step.__self__.player
        self.mask = base.Mask(step)
        self.sensor = setup.Read()
        self.role = role
        self.scale = spread()
        self.trace = None

    def step(self,x,q):
        tick = self.mask.tick
        sensor = self.sensor
        sensor.step(tick,x)
        if sensor.written==tick and sensor.value is not None:
            gain = self.player.effect[0,0]
            before = float((1-gain)/(1+gain))
            after,weight = blend(self.role,before,sensor.value,self.scale)
            if self.role!='table':
                self.player.effect[0,0] = (1-after)/(1+after)
            self.trace = dict(write=tick+1,before=before,seen=sensor.value,after=after,weight=weight)
        return self.mask.step(x,q)


def transform(survey,role,make,*args):
    step = prior.transform(survey,'online',make,*args)
    return Context(step,role).step


if __name__=='__main__':
    setup.run(int(sys.argv[1]),ROOT,ROLES,transform,(Path(__file__),))
