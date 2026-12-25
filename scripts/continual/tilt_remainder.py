"""CL1098. Measure remaining alignment after a bounded preparation."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import drifting_desk as desk
from .drifting_desk import play,prior,source

ROOT = Path('artifacts/cl1098_tilt_remainder')
ROLES = ('residual','generic_tilt')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.mode = role


@contextmanager
def episode(engine,g,item,last,learner):
    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,law='carry',modeTilt=learner.mode)
        return engine(header,sample)
    with prior.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup():
    with (desk.setup(),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='tilt_remainder',
                                      Calibration=Memory,episode=episode)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
