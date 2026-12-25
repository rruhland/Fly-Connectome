"""CL1078. Keep a response posterior and measure the paddle before play."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import json
import sys

from . import unbroken_response as prior,mode_play as trained
from .unbroken_response import play,source

ROOT = Path('artifacts/cl1078_rate_memory')
ROLES = ('local','independent','displaced','bank')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.variant = role


def condition(name,g,model):
    assert name in ROLES
    if name=='displaced':
        starts = json.loads((prior.ROOT/'results.json').read_text())['starts']
        model = starts[(g+2)%4]['response']
    return dict(kernel=None if name=='bank' else trained.kernel(model),rho=0. if name=='independent' else .65)


@contextmanager
def episode(engine,g,item,last,learner):
    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,rate=condition(learner.variant,g,learner.response))
        return engine(header,sample)
    with prior.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup():
    with (prior.setup(),patch.multiple(play,ROOT=ROOT,SCRIPT='correlated_writes',ROLES=ROLES,
                                       Calibration=Memory,episode=episode)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
