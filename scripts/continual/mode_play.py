"""CL1039. Use one inferred oscillatory response through later releases."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import changing_clock as base,tool_modes as fit
from .changing_clock import play,sim

ROOT = Path('artifacts/cl1039_mode_play')
ROLES = ('local','swapped')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def kernel(params):
    if params['gain']==0:
        return [0.]*30
    ticks = np.arange(31)/30
    history = np.r_[0.,np.ones(30)]
    x = fit.signal(ticks,history,ticks[1:],params['w'],params['d'])
    return (x*params['gain']).tolist()


def swapped(g):
    first = sim.play.read(base.path((g+2)%4))[0]
    return fit.identify(fit.camera.observe(first['trace'],0,2.,0.),first['delay_ms'])


class Memory(base.Timing):
    def __init__(self,k):
        super().__init__('startup')
        self.condition = k
        self.params = None

    def finish(self,trace,first):
        if first:
            self.params = fit.identify(fit.camera.observe(trace,0,2.,0.),self.start_age)


@contextmanager
def episode(engine,g,item,last,learner):
    response = None if last is None else kernel(learner.params)
    def send(header,sample):
        if sample is not None and 'delay' in sample:
            sample = dict(sample,response=response)
        return engine(header,sample)
    with base.episode(send,g,item,last,learner) as (initial,act,worlds):
        initial.update(tool_mode=learner.params)
        yield initial,act,worlds
    if last is None and learner.condition=='swapped':
        learner.params = swapped(g)


def study():
    return patch.multiple(play,ROOT=ROOT,SCRIPT='mode_play',ROLES=ROLES,
                          Calibration=Memory,episode=episode,offers=base.offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
