"""CL1074. Assign each response to every continuous development history."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys

from . import unbroken_response as prior
from .unbroken_response import play,old

ROOT = Path('artifacts/cl1074_paddle_crossing')
ROLES = old.TOOLS


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.fixture = role


@contextmanager
def episode(engine,g,item,last,learner):
    # Only the evaluator sees which response was assigned.
    key = item[0][0]
    key['flex'] = learner.fixture!='rigid'
    with (patch.object(old,'TOOLS',(learner.fixture,)*4),
          prior.episode(engine,g,item,last,learner) as out):
        yield out


@contextmanager
def setup():
    with (prior.setup(),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
