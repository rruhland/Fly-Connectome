"""CL1083. Compare online estimates of the current setup's rebound."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import short_desk as panel
from .short_desk import prior,play,source

ROOT = Path('artifacts/cl1083_ball_law')
ROLES = ('mean','last','constant')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.law = role


@contextmanager
def episode(engine,g,item,last,learner):
    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,law=learner.law)
        return engine(header,sample)
    with prior.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup():
    with (panel.setup(),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='ball_law',
                                       Calibration=Memory,episode=episode)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
