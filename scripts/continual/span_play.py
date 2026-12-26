"""CL1154. Direct motor with two parallel response observers."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import roll_grip as prior
from .roll_grip import play,desk

ROOT = Path('artifacts/cl1154_span_play')
ROLES = ('split','long')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('blade')
        self.span = role


@contextmanager
def episode(engine,g,item,last,learner):
    def send(header,sample):
        if header and header.get('commands'):
            header = dict(header,span=learner.span)
        return engine(header,sample)
    with prior.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='span_play',
                                     Calibration=Memory,episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
